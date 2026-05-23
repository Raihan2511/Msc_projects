"""API service for handling hotel booking requests."""

from loguru import logger
import requests
from pipecat.services.llm_service import FunctionCallParams
from src.services.session import RedisSessionStore
from config.settings import API_URL, DEFAULT_PAYLOAD
from pipecat.transports.services.livekit import LiveKitTransport,LiveKitTransportMessageFrame
from livekit.api import LiveKitAPI
from livekit.protocol.room import SendDataRequest
import asyncio
def api_call_with_transport(room_name):
    async def handle_api_call(params: FunctionCallParams):
        """Handle API call to get hotel room availability."""
        
        headers = {'Content-Type': 'application/json'}
        payload = params.arguments
        logger.info(f"API call payload: {payload}")
        formatted_payload = {}
        for key,value in payload.items():
            if type(value) is str:
                formatted_payload[key] = value.replace("-","/")
        formatted_payload['room_id'] = room_name
        response = requests.post(API_URL, json=formatted_payload, headers=headers)
        try:
            data = response.json()
            # logger.info(f"API response: {data}")
            
            room_context = "Available rooms for selection:\n"
            for index, room in enumerate(data.get("rooms", [])):
                # Build context string
                room_context += f"{index+1}. {room.get('name')} (Code: {room.get('code')})\n"
                room_context += f"   - {room.get('description')}\n"
                room_context += f"   - Max occupants: {room.get('max_occupants')}\n"
                amenity_desc = [a.get("description", "") for a in room.get("amenities", [])[:3]]
                room_context += f"   - Features: {', '.join(amenity_desc)}\n\n"

            # Send only the string context to LLM
            result = f"{room_context}User can select by position (first, second, last, etc.) or by room name/features."

            await params.result_callback(result)
            
            await asyncio.sleep(10)  # Ensure previous message is sent before sending new one
            
            try:
                # api = LiveKitAPI()
                
                # await api.room.send_data(
                #     send=SendDataRequest(
                #         room=room_name,
                #         data="Processing".encode(),
                #         topic="status",
                #     )
                # )
                pass
            except Exception as e:
                pass
                
        except Exception as e:
            await params.result_callback({"error": str(e),"response":response.text,"payload":params.arguments})
    return handle_api_call


