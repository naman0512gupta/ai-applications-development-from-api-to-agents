import json
import aiohttp
import requests

from commons.models.message import Message
from commons.models.role import Role
from t1_llm_api.openai.base import BaseOpenAIClient


class CustomOpenAIClient(BaseOpenAIClient):
    """
    Custom HTTP client for OpenAI Chat Completions API.

    This implementation uses raw HTTP requests (requests/aiohttp) instead of
    the official SDK, providing more control over the HTTP layer and demonstrating
    how to interact with the API directly.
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
            ValueError: If the API response contains no choices.
            Exception: If the HTTP request fails (non-200 status code).

        Note:
            The system prompt is automatically prepended to the messages.
            The response is printed to stdout before being returned.
        """
        #TODO:
        # https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
        # - Prepare headers with authorization and content type
        # - Prepare message history with System prompt
        # - Execute post request to AI API (use `requests`)
        # - Parse response
        # - Print response to console
        # - Return ASSISTANT message
        headers = {
            "Content-Type": "application/json",
            "Authorization": self._api_key
        }

        messages_dict = [
            {"role": Role.SYSTEM, "content": self.system_prompt},
            *[message.to_dict() for message in messages]
        ]

        payload = {
            "model": self._model_name,
            "messages": messages_dict
        }

        res = requests.post(
            url = self._endpoint,
            headers = headers,
            json = payload
        )

        if res.status_code == 200:
            output = res.json()
            choices = output.get("choices", [])
            if choices:
                content = choices[0].get("message", {}).get("content")
                print(content)
                return Message(role=Role.ASSISTANT, content=content)
            raise ValueError("No choice present in the response")
        else:
            raise Exception(f"HTTP {res.status_code}: {res.text}")

    async def stream_response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a streaming response using raw HTTP with Server-Sent Events (SSE).

        The response is streamed token-by-token using OpenAI's SSE format,
        with each chunk printed immediately as it arrives.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters for the API (currently unused).

        Returns:
            Message: The complete AI response message after all chunks are received.

        Note:
            The system prompt is automatically prepended to the messages.
            Each token is printed to stdout as it arrives.
            Uses Server-Sent Events (SSE) format where each line starts with "data: ".
        """
        #TODO:
        # https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create (Streaming tab)
        # - Prepare headers with authorization and content type
        # - Prepare message history with System prompt
        # - Execute post request to AI API (use `aihttp`)
        # - Handle stream with chunks
        # - Parse response
        # - Print chunks to console
        # - Return ASSISTANT message

        headers = [
            "Content-Type: application/json",
            f"Authorization: Bearer ${self.api_key}"
        ]

        messages_dict = [
            {"role": Role.SYSTEM, "content": self.system_prompt},
            *[message.to_dict() for message in messages]
        ]

        payload = {
            "model": self._model_name,
            "messages": messages_dict
        }

        final_response = []

        async with aiohttp.ClientSession() as session:
            async with session.post(url=self._endpoint, headers=headers, json=payload) as res:
                if res.status == 200:
                    async for line in res.content:
                        line_str = line.decode('utf-8').strip()
                        if line_str.startswith('data: '):
                            chunk = line_str[6:].strip()
                            if chunk == '[DONE]':
                                print()
                            else:
                                content = self._parse_content(chunk)
                                print(content)
                                final_response.append(content)
                else:
                    error = await res.text()
                    print(f'response {res.status} error: {error}')

                return Message(role=Role.ASSISTANT, content=''.join(final_response))

    def _parse_content(self, data: str):
        """
        Extract content from a streaming data chunk.

        Parses the JSON data from an SSE chunk and extracts the content delta.

        Args:
            data (str): The JSON string from the SSE data field.

        Returns:
            str: The content text from the chunk, or empty string if no content.
        """
        content = json.loads(data)
        if choice := content.get('choices'):
            delta = choice[0].get('delta', {})
            return delta.get('content', '')
        return ''


