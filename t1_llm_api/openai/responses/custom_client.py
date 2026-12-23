import json
import aiohttp
import requests

from commons.models.message import Message
from commons.models.role import Role
from t1_llm_api.openai.base import BaseOpenAIClient


class CustomOpenAIResponsesClient(BaseOpenAIClient):
    """
    Custom HTTP client for OpenAI Responses API.

    This implementation uses raw HTTP requests (requests/aiohttp) instead of
    the official SDK, demonstrating how to interact with the Responses API directly
    and handle its unique event-based streaming format.
    """

    def response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a synchronous response using raw HTTP POST request.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters for the API (currently unused).

        Returns:
            Message: The AI's response message.

        Raises:
            ValueError: If the API response contains no output text.
            Exception: If the HTTP request fails (non-200 status code).

        Note:
            Uses the Responses API format with 'instructions' and 'input' parameters.
            The response is printed to stdout before being returned.
        """
        #TODO:
        # https://developers.openai.com/api/docs/guides/text?lang=curl
        # - Prepare headers with authorization and content type
        # - Prepare input messages
        # - Execute post request to AI API (use `requests`)
        # - Parse response
        # - Print response to console
        # - Return ASSISTANT message
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}"
        }

        payload = {
            "instructions": self._system_prompt,
            "input": [message.to_dict() for message in messages],
            "model": self._model_name
        }

        res = requests.post(
            url=self._endpoint, 
            headers=headers,
            json=payload
        )

        if res.status_code == 200:
            data = res.json()
            output = data.get('output', [])
            for item in output:
                if item.get("type") == "message":
                    content = item.get('content', [])
                    for chunk in content:
                        if chunk.get("type") == "output_text":
                            text = chunk.get('text', '')
                            print(text)
                            return Message(role=Role.ASSISTANT, content=text)
        else:
            raise Exception(f"HTTP {res.status_code}: {res.text}")

    async def stream_response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a streaming response using raw HTTP with event-based streaming.

        The Responses API uses a different SSE format than Chat Completions,
        with explicit event types and data fields.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters for the API (currently unused).

        Returns:
            Message: The complete AI response message after all deltas are received.

        Note:
            Uses event-based Server-Sent Events (SSE) format.
            Listens for 'response.output_text.delta' events to build the response.
            Each line with "event: " specifies the event type, followed by "data: " with the payload.
        """
        #TODO:
        # https://developers.openai.com/api/docs/guides/text?lang=curl
        # - Prepare headers with authorization and content type
        # - Prepare input messages
        # - Execute post request to AI API (use `aiohttp`)
        # - Handle stream with events
        # - Parse response
        # - Print chunks to console
        # - Return ASSISTANT message
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}"
        }

        payload = {
            "instructions": self._system_prompt,
            "input": [message.to_dict() for message in messages],
            "model": self._model_name,
            "stream": True
        }

        connector = aiohttp.TCPConnector(ssl=False)
        async with aiohttp.ClientSession() as session:
            async with session.post(url=self._endpoint, headers=headers, json=payload) as res:
                if res.status == 200:
                    content = []
                    async for line in res.content:
                        line_str = line.decode('utf-8').strip()
                        if line_str.startswith('data: '):
                            data = json.loads(line_str[6:])
                            datatype = data.get('type')
                            if datatype == 'response.output_text.delta':
                                chunk = data.get('delta','')
                                print(chunk, end='')
                                content.append(chunk)
                else:
                    error_text = await res.text()
                    print(f"{res.status} {error_text}")

        print()
        return Message(role=Role.ASSISTANT, content=''.join(content))

