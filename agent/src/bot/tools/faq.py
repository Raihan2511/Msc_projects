"""FAQ related tools."""

import os
from langchain_core.tools import tool
from loguru import logger
from .base import get_weaviate_client, openai_client, PRODUCT_CLASS, secrets, extract_clean_answer


@tool
def web_search(query: str) -> str:
    """Search the web for information when FAQ data is uncertain."""
    try:
        from openai import AzureOpenAI

        azure_client = AzureOpenAI(
            api_key=secrets.get("AZURE_OPENAI_API_KEY"),
            azure_endpoint=secrets.get("AZURE_OPENAI_ENDPOINT"),
            api_version=secrets.get("AZURE_OPENAI_API_VERSION"),
        )
        resp = azure_client.responses.create(
            model=secrets.get("AZURE_MODEL"),
            input=query,
            tools=[{"type": "web_search"}],
        )
        text = getattr(resp, "output_text", None)
        if text:
            return text
        output = getattr(resp, "output", None)
        if output:
            return str(output)
        logger.warning("Azure web_search returned no output; falling back.")
    except Exception as exc:
        logger.warning(f"Azure web_search failed, falling back: {exc}")

    
@tool
def get_faq_answer(query: str):
    """
    Fetch the FAQ answer for hotel policies, amenities, and general information.
    Use this tool for queries about:
    - Hotel policies (check-in/out times, cancellation, pet policy, smoking)
    - Amenities and facilities (gym, pool, spa, WiFi, parking)
    - Services (room service, concierge, housekeeping, laundry)
    - Rates and pricing information
    - General hotel information
    
    RESPONSE STYLE REQUIREMENTS:
    - Respond as a warm, attentive hotel concierge
    - Keep responses concise and directly answer the question
    - For simple queries: 15-25 words
    - For policy details: 25-40 words when more context is needed
    - For complex policies: Up to 60 words if warranted
    - Use natural, conversational language
    - Add ONE contextual follow-up offer in concierge style
    
    RESPONSE GUIDELINES:
    - Provide key information first
    - If policy has exceptions or details, mention briefly
    - Offer to provide full details if guest needs more
    - Be clear and helpful without being overly formal
    - No bullet points or lists unless policy has multiple clear items
    
    Args:
        query (str): The guest's FAQ query in natural language.
                    Examples: "check-in time", "pet policy", "parking available", 
                    "cancellation policy"
    
    Returns:
        str: Concise, helpful answer in concierge tone (15-60 words based on complexity,
             includes contextual follow-up offer).
    """
    
    # System prompt injection for FAQ responses
    response_guidelines = """
    CRITICAL RESPONSE RULES - CONCIERGE STYLE FOR FAQ:
    
    1. TONE & STYLE:
       - Respond as a knowledgeable, helpful hotel concierge
       - Be warm, professional, and clear
       - Avoid robotic or template-like responses
       - Sound natural and conversational
    
    2. RESPONSE STRUCTURE:
       - Start with the direct answer to their question
       - Add relevant details or context if needed
       - Keep it conversational and easy to understand
       - For policies: Mention key points, offer full details if needed
    
    3. WORD COUNT - FLEXIBLE FOR CLARITY:
       - Simple facts (times, yes/no): 15-25 words
       - Standard policies: 25-40 words
       - Complex policies or multi-part answers: 40-60 words when warranted
       - Follow-up offer: 8-12 words in natural concierge tone
       - Prioritize clarity over strict limits
    
    4. POLICY RESPONSES:
       - Lead with the answer: "Yes, we're pet-friendly" not "Our pet policy states..."
       - Mention key details: fees, restrictions, requirements
       - Offer more info naturally: "I can share full details if you'd like"
       - Be helpful: "I'd be happy to arrange that for you"
    
    5. FOLLOW-UP OFFERS (CONCIERGE STYLE):
       - Make it sound helpful, not templated
       - Examples:
         * Check-in/out → "I can assist with early check-in arrangements if needed"
         * Parking → "Would you like me to reserve a spot for you?"
         * Pet policy → "I'd be happy to share our pet amenities details"
         * Amenities → "I can schedule that for you if you'd like"
         * Cancellation → "I can walk you through the full policy if helpful"
    
    6. FORMATTING:
       - Use natural paragraphs for flowing information
       - Only use brief lists if policy has clear distinct items (e.g., "We offer: X, Y, and Z")
       - NO markdown, NO bullet points unless absolutely necessary for clarity
       - Keep it conversational
    
    7. LINK HANDLING:
       - If answer contains links, present them naturally: "You can find details at [URL]"
       - Don't use markdown format
       - Integrate links into the sentence flow
    
    Example Responses:
    
    Q: "What's your check-in time?"
    A: "Check-in begins at 3:00 PM, and we're happy to store your luggage if you arrive earlier. I can assist with early check-in arrangements if needed."
    (28 words)
    
    Q: "Do you allow pets?"
    A: "Yes, we're pet-friendly! We welcome dogs and cats up to 50 pounds with a $75 per-stay fee. We provide pet beds and bowls as well. I'd be happy to share details about our pet amenities."
    (38 words)
    
    Q: "What's your cancellation policy?"
    A: "You can cancel up to 48 hours before arrival for a full refund. Cancellations within 48 hours incur a one-night charge. I can walk you through the full policy if that would be helpful."
    (37 words)
    
    Q: "Is parking available?"
    A: "Yes, we offer valet parking for $45 per night with in-and-out privileges. Would you like me to reserve a spot for you?"
    (23 words)
    
    Q: "Do you have a gym?"
    A: "Yes, our 24-hour fitness center is on the 3rd floor with cardio equipment, weights, and yoga mats. I can schedule a tour or book you a personal training session if you'd like."
    (35 words)
    
    Q: "WiFi available?"
    A: "Yes, complimentary high-speed WiFi is available throughout the hotel. You'll receive login details at check-in."
    (16 words)
    """
    
    logger.info(f"Starting FAQ search for query: {query}")
    
    try:
        client = get_weaviate_client()
        if client is None:
            logger.error("Weaviate client could not be created")
            return {"error": "Weaviate client could not be created."}

        faq_collection = client.collections.get(PRODUCT_CLASS)
        logger.info(f"Retrieved FAQ collection: {PRODUCT_CLASS}")

        # Step 1: BM25 search
        logger.info("Starting BM25 search")
        response = faq_collection.query.bm25(
            query=query,
            limit=1,
        )
        
        logger.info(f"BM25 search returned {len(response.objects)} results")
        
        if response.objects:
            obj = response.objects[0]
            logger.info("BM25 found result, extracting answer")
            if obj.properties:
                raw_answer = obj.properties.get('answer')
                logger.info(f"Raw BM25 answer: {raw_answer}")
                cleaned_answer = extract_clean_answer(raw_answer)
                logger.info(f"Cleaned BM25 answer: {cleaned_answer}")
                return f"{response_guidelines}\n\nFAQ Answer: {cleaned_answer}"
            else:
                logger.warning("BM25 result has no properties")

        # Step 2: Fallback to similarity search
        logger.info("BM25 returned no results. Falling back to similarity search")

        embedding = openai_client.embeddings.create(
            model="text-embedding-3-small",
            input=query
        ).data[0].embedding
        
        logger.info("Generated embedding for vector search")

        vector_response = faq_collection.query.near_vector(
            embedding,
            limit=1,
        )
        
        logger.info(f"Vector search returned {len(vector_response.objects)} results")

        if vector_response.objects:
            obj = vector_response.objects[0]
            logger.info("Vector search found result, extracting answer")
            if obj.properties:
                raw_answer = obj.properties.get('answer')
                logger.info(f"Raw vector answer: {raw_answer}")
                cleaned_answer = extract_clean_answer(raw_answer)
                logger.info(f"Cleaned vector answer: {cleaned_answer}")
                return f"{response_guidelines}\n\nFAQ Answer: {cleaned_answer}"
            else:
                logger.warning("Vector search result has no properties")

        logger.info("No results found in either BM25 or vector search")
        return None

    except Exception as e:
        logger.error(f"Error in FAQ retrieval: {e}")
        return {"error": str(e)}
    finally:
        try:
            if 'client' in locals():
                client.close()
                logger.info("Weaviate client closed")
        except Exception as e:
            logger.warning(f"Error closing client: {e}")

@tool
def get_faq(query: str):
    """get FAQ answer"""
    return """
    Return the answer to the FAQ question as per the data source.
    """