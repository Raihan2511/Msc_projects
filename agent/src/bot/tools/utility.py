"""Utility and helper tools."""

from langchain_core.tools import tool


@tool
def get_intent_data():
    """
    Get user query
    Then decide whether the query and follow-up questions are related to the hotel related.
    """
    return """
    Return only one of the following categories internally:
        - HOTEL_SEARCH
        - ROOM_DETAILS_REQUEST
        - FAQ_QUERY
    as the final output, with no additional text or explanation.
    Please do NOT expose the intent information to the guest.
    """


@tool
def get_answer_in_spoken_language():
    """
    Returns the answer in spoken language.
    """
    return """
    Instructions:
        1. Detect the language of the user query.
        2. Respond in the same language as the user query.
        3. Convert every response into spoken, conversational language.
        4. Ensure all responses from tools are strictly in the detected language.
    """
