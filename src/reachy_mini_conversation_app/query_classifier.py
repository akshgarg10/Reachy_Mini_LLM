"""Query classifier for determining if a query needs complex reasoning or simple response."""

import re
import logging
from typing import Literal

logger = logging.getLogger(__name__)

# Keywords that suggest complex reasoning is needed
COMPLEX_KEYWORDS = [
    # Reasoning questions
    "why", "how", "explain", "analyze", "compare", "contrast", "evaluate",
    "what are the reasons", "what causes", "what are the implications",
    "what would happen if", "what is the relationship between",
    
    # Recommendations
    "recommend", "suggest", "advise", "what should", "what would you suggest",
    "what do you think", "what's your opinion", "what's the best",
    "which is better", "should i", "would you recommend",
    
    # Analysis
    "analyze", "break down", "examine", "investigate", "assess",
    "what are the pros and cons", "what are the advantages",
    
    # Problem solving
    "solve", "fix", "troubleshoot", "debug", "figure out",
    "how do i fix", "how can i solve", "what's wrong with",
    
    # Planning
    "plan", "strategy", "approach", "how should i approach",
    "what steps", "how do i go about",
    
    # Deep questions
    "what if", "suppose", "imagine", "hypothetically",
]

# Patterns that suggest simple responses
SIMPLE_PATTERNS = [
    r"^(hi|hello|hey|greetings)",
    r"^(yes|no|ok|okay|sure|thanks|thank you)",
    r"^(what time|what's the time)",
    r"^(what day|what's the date)",
    r"^(how are you|how's it going)",
    r"^(tell me a joke|make me laugh)",
    r"^(what can you do|what are your capabilities)",
]


def classify_query(query: str) -> Literal["simple", "complex"]:
    """Classify a query as needing simple or complex reasoning.
    
    Args:
        query: The user's query/transcription
        
    Returns:
        "simple" for quick responses, "complex" for deep reasoning
    """
    if not query or not query.strip():
        return "simple"
    
    query_lower = query.lower().strip()
    
    # Check for simple patterns first (quick exit)
    for pattern in SIMPLE_PATTERNS:
        if re.search(pattern, query_lower):
            logger.debug(f"Query classified as SIMPLE (pattern match): {query[:50]}")
            return "simple"
    
    # Check for complex keywords
    for keyword in COMPLEX_KEYWORDS:
        if keyword in query_lower:
            logger.debug(f"Query classified as COMPLEX (keyword '{keyword}'): {query[:50]}")
            return "complex"
    
    # Check query length and structure
    # Longer queries with question marks often need reasoning
    if len(query.split()) > 15 and "?" in query:
        logger.debug(f"Query classified as COMPLEX (long question): {query[:50]}")
        return "complex"
    
    # Multiple question marks suggest complex reasoning
    if query.count("?") > 1:
        logger.debug(f"Query classified as COMPLEX (multiple questions): {query[:50]}")
        return "complex"
    
    # Default to simple for short, straightforward queries
    logger.debug(f"Query classified as SIMPLE (default): {query[:50]}")
    return "simple"

