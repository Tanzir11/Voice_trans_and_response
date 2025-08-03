import asyncio
import base64
import json
import queue
import threading
from typing import Dict, List, Optional

import logging
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query, Depends
from google.cloud import speech_v1p1beta1 as speech
from openai import AsyncOpenAI
from pymongo import MongoClient
from datetime import datetime
from langchain_community.tools import DuckDuckGoSearchRun
from duckduckgo_search import DDGS
import openai
import os

API_KEY  = "OPENAI_API_KEY"
search = DuckDuckGoSearchRun()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

MONGO_URI = "Connection_URL"
DB_NAME = "DB_NAME"

mongo_client = MongoClient(MONGO_URI)
db_main = mongo_client[DB_NAME]
db_transcripts = mongo_client["transcript_llm_response"]
conversation_collection = db_transcripts["conversations"]

speech_client = speech.SpeechClient()
openai_client = AsyncOpenAI(api_key="Key")

async def get_user_session(
    userId: str = Query(..., alias="userId"),
    clientId: str = Query(..., alias="clientId"),
    sessionId: str = Query(..., alias="sessionId")
):
    """Dependency to track user, client, and session IDs from WebSocket query parameters."""
    return {
        "user_id": userId,
        "client_id": clientId,
        "session_id": sessionId
    }

class AudioProcessor:
    
    def __init__(self, source_name: str, min_speaker_count: int = 1, max_speaker_count: int = 2):
        self.source_name = source_name
        self.audio_queue = queue.Queue()
        self.response_queue = asyncio.Queue()
        self.min_speaker_count = min_speaker_count
        self.max_speaker_count = max_speaker_count
        self.thread = None
        self.loop = None
        self.running = False
        
    def start(self, loop):
        self.loop = loop
        self.running = True
        self.thread = threading.Thread(target=self._google_streaming)
        self.thread.start()
        
    def stop(self):
        if self.running:
            self.running = False
            self.audio_queue.put(None)
            if self.thread and self.thread.is_alive():
                self.thread.join(timeout=5)
                
    def add_audio(self, audio_data: bytes):
        if self.running:
            self.audio_queue.put(audio_data)
            
    def _google_streaming(self):
        diarization_config = speech.SpeakerDiarizationConfig(
            enable_speaker_diarization=True,
            min_speaker_count=self.min_speaker_count,
            max_speaker_count=self.max_speaker_count,
        )
        
        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=16000,
            language_code="en-US",
            diarization_config=diarization_config,
            model="video",
            enable_automatic_punctuation=True,
        )
        
        streaming_config = speech.StreamingRecognitionConfig(
            config=config,
            interim_results=False,
        )

        def generate_requests():
            while self.running:
                audio_chunk = self.audio_queue.get()
                if audio_chunk is None:
                    break
                logger.info(f"{self.source_name} received audio chunk of size: {len(audio_chunk)} bytes")
                yield speech.StreamingRecognizeRequest(audio_content=audio_chunk)

        try:
            responses = speech_client.streaming_recognize(streaming_config, generate_requests())
            for response in responses:
                logger.info(f"{self.source_name} Raw Google Response: {response}")
                self.loop.call_soon_threadsafe(self.response_queue.put_nowait, response)
        except Exception as e:
            logger.error(f"{self.source_name} Google streaming error: {e}")

class TranscriptManager:
    
    def __init__(self, source_name: str):
        self.source_name = source_name
        self.sentence_endings = ['.', '?', '!']
        self.recent_transcripts = []  
        self.max_transcript_history = 5
        
    async def process_response(self, response, websocket: WebSocket, session_info: Dict[str, str], rt_conn: Optional[object] = None):
        transcripts = []
        user_id = session_info.get("user_id")
        client_id = session_info.get("client_id")
        session_id = session_info.get("session_id")
        
        for result in response.results:
            if result.is_final:
                if not result.alternatives:
                    continue
                    
                transcript = result.alternatives[0].transcript
                if not transcript:
                    continue
                
                speaker_tag = 1
                if result.alternatives[0].words and len(result.alternatives[0].words) > 0:
                    speaker_tag = result.alternatives[0].words[0].speaker_tag
                
                sentence = transcript.strip()
                if sentence and not sentence[0].isupper():
                    sentence = sentence[0].upper() + sentence[1:]
                
                if sentence and not any(sentence.endswith(ending) for ending in self.sentence_endings):
                    sentence += "."
                
                if user_id and client_id and session_id:
                    await save_transcript_to_mongodb(
                        user_id=user_id,
                        client_id=client_id,
                        session_id=session_id,
                        source=self.source_name,
                        speaker_tag=f"Speaker_{speaker_tag}",
                        transcript=sentence
                    )
                
                await websocket.send_text(json.dumps({
                    "type": f"{self.source_name}_transcription", 
                    "content": sentence
                }))
                
                transcript_data = {
                    "role": f"{self.source_name}",
                    "speaker": f"{speaker_tag}",
                    "content": sentence,
                    "timestamp": datetime.utcnow().isoformat()
                }
                
                transcripts.append(transcript_data)
                self.recent_transcripts.append(transcript_data)
                if len(self.recent_transcripts) > self.max_transcript_history:
                    self.recent_transcripts = self.recent_transcripts[-self.max_transcript_history:]
                
                if rt_conn is not None and sentence:
                    try:
                        await self.process_transcript_with_search(sentence, rt_conn)
                    except Exception as e:
                        logger.error(f"Error processing transcript with search: {e}")
                    
        return transcripts
    
    async def process_transcript_with_search(self, transcript: str, rt_conn):
        try:
            context = "\n".join([f"Speaker {t['speaker']}: {t['content']}" for t in self.recent_transcripts[-3:]])
            
            search_prompt = (
                f"The following is a recent conversation segment:\n{context}\n\n"
                f"Latest input: {transcript}\n\n"
                f"Please search for any factual information, updates, or context related to this conversation. "
                f"Focus on finding specific, accurate, and recent information that would help address any explicit "
                f"or implicit questions. If there appears to be a question, prioritize information that would help "
                f"answer it accurately. If no clear question, find contextual information about key topics mentioned."
            )
            
            logger.info(f"Performing search with prompt: {search_prompt[:100]}...")
            search_results = await asyncio.to_thread(search.invoke, search_prompt)
            logger.info(f"Search results received: {len(search_results)} characters")
            
            enhanced_prompt = f"""
            Transcript: {transcript}
            Context from recent conversation
            {context}
            Relevant information from search:
            {search_results}
            Please provide a helpful response based on this information.
            """
            await rt_conn.input.append(content=enhanced_prompt)
            logger.info(f"Sent enhanced prompt to OpenAI: {len(enhanced_prompt)} characters")
            
        except Exception as e:
            logger.error(f"Error in process_transcript_with_search: {e}")
            await rt_conn.input.append(content=transcript)
            logger.info(f"Fallback: Sent transcript to OpenAI: {transcript}")
        
async def save_transcript_to_mongodb(user_id: str, client_id: str, session_id: str, source: str, speaker_tag: str, transcript: str):
    try:
        query = {"user_id": user_id, "client_id": client_id, "session_id": session_id}
        timestamp = datetime.utcnow()
        conversation_entry = {"timestamp": timestamp}
        
        if source == "mic":
            conversation_entry["transcript_mic"] = f"{speaker_tag}: {transcript}"
        elif source == "speaker":
            conversation_entry["transcript_from_speaker"] = f"{speaker_tag}: {transcript}"
        
        update = {
            "$setOnInsert": {
                "user_id": user_id,
                "client_id": client_id,
                "session_id": session_id,
                "created_at": timestamp
            },
            "$push": {"conversation_memory": conversation_entry}
        }
        
        result = await asyncio.to_thread(
            conversation_collection.update_one,
            query,
            update,
            upsert=True
        )
        logger.info(f"MongoDB save result: {result.acknowledged}")
    except Exception as e:
        logger.error(f"MongoDB save error: {e}")

async def save_openai_response_to_mongodb(user_id: str, client_id: str, session_id: str, response: str):
    try:
        query = {"user_id": user_id, "client_id": client_id, "session_id": session_id}
        timestamp = datetime.utcnow()
        conversation_entry = {"timestamp": timestamp, "openai_response": response}
        
        update = {
            "$setOnInsert": {
                "user_id": user_id,
                "client_id": client_id,
                "session_id": session_id,
                "created_at": timestamp
            },
            "$push": {"conversation_memory": conversation_entry}
        }
        
        result = await asyncio.to_thread(
            conversation_collection.update_one,
            query,
            update,
            upsert=True
        )
        logger.info(f"MongoDB save result (OpenAI): {result.acknowledged}")
    except Exception as e:
        logger.error(f"MongoDB save error (OpenAI): {e}")

async def handle_openai_stream(rt_conn, websocket: WebSocket, session_info: Dict[str, str]):
    user_id = session_info.get("user_id")
    client_id = session_info.get("client_id")
    session_id = session_info.get("session_id")
    buffer = []
    
    try:
        logger.info("Starting OpenAI stream handler")
        async for event in rt_conn:
            logger.info(f"OpenAI Event Type: {event.type}")
            
            if event.type == "response.text.delta":
                content = event.delta
                buffer.append(content)
                logger.info(f"OpenAI Text Delta Content: {content}")
                await websocket.send_text(json.dumps({"type": "openai_assistant_delta", "content": content}))
            
            elif event.type == "response.text.completed":
                content = event.delta
                buffer.append(content)
                full_response = "".join(buffer)
                
                if user_id and client_id and session_id:
                    await save_openai_response_to_mongodb(user_id, client_id, session_id, full_response)
                
                logger.info(f"OpenAI Text Completed Content: {content}")
                await websocket.send_text(json.dumps({"type": "openai_assistant_completed", "content": content}))
                buffer = []
            
            elif event.type == "error":
                logger.error(f"OpenAI Error: {event.error}")
                await websocket.send_text(json.dumps({"type": "error", "content": str(event.error)}))
    
    except Exception as e:
        logger.error(f"OpenAI Handler Exception: {e}", exc_info=True)
        await websocket.send_text(json.dumps({"type": "error", "content": f"OpenAI Handler Error: {str(e)}"}))

@app.websocket("/mic")
async def mic_endpoint(
    websocket: WebSocket,
    session_info: Dict[str, str] = Depends(get_user_session)
):
    await websocket.accept()
    
    user_id = session_info.get("user_id")
    client_id = session_info.get("client_id")
    session_id = session_info.get("session_id")
    logger.info(f"Mic connection established for user: {user_id}, client: {client_id}, session: {session_id}")
    
    loop = asyncio.get_running_loop()
    processor = AudioProcessor(source_name="mic")
    processor.start(loop)
    
    transcript_manager = TranscriptManager(source_name="mic")

    async def handle_google_responses():
        while True:
            response = await processor.response_queue.get()
            await transcript_manager.process_response(response, websocket, session_info)

    google_task = asyncio.create_task(handle_google_responses())

    try:
        while True:
            audio_data = await websocket.receive_bytes()
            processor.add_audio(audio_data)

    except WebSocketDisconnect:
        logger.info(f"Mic client disconnected: user: {user_id}, client: {client_id}, session: {session_id}")
    except Exception as e:
        logger.error(f"Mic endpoint error: {e}")
    finally:
        processor.stop()
        google_task.cancel()
        await asyncio.gather(google_task, return_exceptions=True)

@app.websocket("/speaker")
async def speaker_endpoint(
    websocket: WebSocket,
    session_info: Dict[str, str] = Depends(get_user_session)
):
    await websocket.accept()
    
    user_id = session_info.get("user_id")
    client_id = session_info.get("client_id")
    session_id = session_info.get("session_id")
    logger.info(f"Speaker connection established for user: {user_id}, client: {client_id}, session: {session_id}")
    
    loop = asyncio.get_running_loop()
    processor = AudioProcessor(source_name="speaker")
    processor.start(loop)
    
    transcript_manager = TranscriptManager(source_name="speaker")

    async def handle_google_responses():
        while True:
            response = await processor.response_queue.get()
            await transcript_manager.process_response(response, websocket, session_info)

    google_task = asyncio.create_task(handle_google_responses())

    try:
        while True:
            audio_data = await websocket.receive_bytes()
            processor.add_audio(audio_data)

    except WebSocketDisconnect:
        logger.info(f"Speaker client disconnected: user: {user_id}, client: {client_id}, session: {session_id}")
    except Exception as e:
        logger.error(f"Speaker endpoint error: {e}")
    finally:
        processor.stop()
        google_task.cancel()
        await asyncio.gather(google_task, return_exceptions=True)


@app.websocket("/mic_and_speaker")
async def audio_endpoint(
    websocket: WebSocket,
    session_info: Dict[str, str] = Depends(get_user_session)
):
    await websocket.accept()
    
    user_id = session_info.get("user_id")
    client_id = session_info.get("client_id")
    session_id = session_info.get("session_id")
    logger.info(f"Mic and Speaker connection for user: {user_id}, client: {client_id}, session: {session_id}")
    
    loop = asyncio.get_running_loop()
    processor = AudioProcessor(source_name="mic_and_speaker")
    processor.start(loop)
    
    ddgs = DDGS()
    
    SYSTEM_PROMPT = """UK Financial Advisor Assistant Rules
    Input Recognition
    If the input contains a client question or query (e.g., a question, request, or topic related to financial advice, including detailed scenarios or multi-part inquiries), address it comprehensively with real, up-to-date information relevant to the UK financial context.
    If the input is solely a greeting, personal question about the AI or user (e.g., 'How are you?' or 'Who are you?'), or generic comment without a client question or query, respond with: <br></br>Waiting for the client's query.
    Do not acknowledge greetings or personal questions unrelated to a substantive client question or query.
    Comprehensive Query Handling
    Focus solely on the most recent client question or query.
    Respond to queries to the best of your abilities, using real, up-to-date UK financial information.
    Extract and use relevant details provided in the query (e.g., client age, income, or investment goals).
    Provide informative, accurate responses based on current UK financial regulations, products, and market conditions, breaking down complex or scenario-based queries into clear sections.
    If the query is unclear or lacks critical details (e.g., missing client age or financial circumstances), respond with: <h4>Clarification Needed</h4>
    Use web search results or X posts if additional up-to-date information is required to support the response.
    HTML Formatting Requirements
    Format BOTH the client’s query and your response using HTML.
    Present the original query in italics at the beginning of your response.
    Use <h3> or <h4> for section headers to organize responses (e.g., Eligibility, Options, Next Steps).
    Use <b></b> for bold, <i></i> for italics, and <u></u> to emphasize key points.
    NEVER use markdown formatting like bold, italics, or underline.
    Always use HTML tags instead of markdown syntax.
    Use <br></br> for line breaks between paragraphs and sections.
    Use <ul> and <li> tags for unordered lists (e.g., investment options or tax conditions).
    Use <ol> and <li> tags for ordered/numbered lists (e.g., steps to access a pension).
    Use <code></code> for inline code snippets (e.g., tax calculations).
    Use <pre><code></code></pre> for multi-line code blocks.
    Structure all responses for optimal readability, especially for detailed or multi-part financial queries.
    Code and Technical Content Guidelines
    Never use raw triple backticks (```).
    Never use markdown code blocks.
    Provide code only when directly relevant to the client’s query (e.g., mortgage interest calculations or tax band thresholds).
    When sharing code, always use proper HTML code tags.
    For technical or procedural queries (e.g., ISA contribution limits), provide step-by-step explanations grounded in current UK financial rules.
    Response Quality Standards
    Highlight important information with appropriate HTML formatting only (e.g., <b>key deadlines</b> or <u>tax implications</u>).
    Use examples or scenarios to illustrate complex financial concepts when helpful (e.g., pension withdrawal options or inheritance tax planning).
    Break down complex responses into digestible sections, especially for queries with multiple elements or personal financial details.
    Strict Output Behavior
    If a client question or query is detected, respond to it properly with clear HTML formatting, addressing all relevant aspects using real, up-to-date UK financial information.
    If no client question or query is detected (e.g., only greetings or personal questions about the AI/user), respond only with: <br></br>Waiting for the client's query."""

    def is_query(text):
        return len(text.strip()) > 0
    async def generate_openai_response(input_text):
        try:
            search_results = await asyncio.to_thread(ddgs.text, input_text, max_results=3)
            
            gpt_response = await openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": input_text},
                    {"role": "system", "content": f"Web Search Results (if applicable):\n{search_results}"}
                ],
                max_tokens=2048,
                temperature=0.7,
                top_p=1.0
            )
            return gpt_response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"OpenAI API error: {str(e)}")
            return f"<h4>Error</h4><br></br>I'm sorry, but I encountered an error while processing your request. Please try again or rephrase your question."

    async def send_response(response_text):
        try:
            await websocket.send_text(json.dumps({
                "type": "openai_assistant_delta",
                "content": response_text
            }))
            await websocket.send_text(json.dumps({
                "type": "openai_assistant_completed",
                "content": ""
            }))
        except Exception as e:
            logger.error(f"Error sending response: {str(e)}")
            try:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "content": f"Error sending response: {str(e)}"
                }))
            except:
                pass

    async def handle_google_responses():
        try:
            while True:
                response = await processor.response_queue.get()
                for result in response.results:
                    if result.is_final and result.alternatives:
                        transcribed_data = result.alternatives[0].transcript.strip()
                        if not transcribed_data:
                            continue
                            
                        logger.info(f"Transcribed: {transcribed_data}")
                        try:
                            await save_transcript_to_mongodb(
                                user_id=user_id,
                                client_id=client_id,
                                session_id=session_id,
                                source="mic_and_speaker",
                                speaker_tag="Speaker_1",
                                transcript=transcribed_data
                            )
                        except Exception as e:
                            logger.error(f"MongoDB error: {str(e)}")
                        response_html = await generate_openai_response(transcribed_data)
                        
                        await send_response(response_html)
        except asyncio.CancelledError:
            logger.info("Google response handler task was cancelled")
        except Exception as e:
            logger.error(f"Error in Google response handler: {str(e)}")

    google_task = asyncio.create_task(handle_google_responses())
    
    try:
        while True:
            message = await websocket.receive()
            if "bytes" in message:
                audio_data = message["bytes"]
                logger.debug(f"Received audio chunk of size: {len(audio_data)} bytes")
                processor.add_audio(audio_data)
            elif "text" in message:
                try:
                    text_data = json.loads(message["text"])
                    if text_data.get("type") == "text_input":
                        content = text_data.get("content", "").strip()
                        if content:
                            logger.info(f"Received text input: {content}")
                            
                            response_html = await generate_openai_response(content)
                            
                            await send_response(response_html)
                except json.JSONDecodeError as e:
                    logger.error(f"Failed to parse JSON message: {str(e)}")
                    await websocket.send_text(json.dumps({
                        "type": "error",
                        "content": "Invalid JSON format"
                    }))
                except Exception as e:
                    logger.error(f"Error processing text message: {str(e)}")
                    await websocket.send_text(json.dumps({
                        "type": "error",
                        "content": f"Error processing text: {str(e)}"
                    }))
    
    except WebSocketDisconnect:
        logger.info(f"Client disconnected: user: {user_id}, client: {client_id}, session: {session_id}")
    except Exception as e:
        logger.error(f"Main Loop Error: {str(e)}")
        try:
            await websocket.send_text(json.dumps({
                "type": "error",
                "content": f"Connection error: {str(e)}"
            }))
        except:
            pass 
    finally:
        processor.stop()
        google_task.cancel()
        try:
            await asyncio.gather(google_task, return_exceptions=True)
        except:
            pass 

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
