"""
Enhanced fuzzy matching utilities for room and offer name matching.
Handles STT errors, spelling variations, and duplicate names without regex.
"""

from difflib import SequenceMatcher


def handle_number_letter_patterns(text):
    """Convert number words and letter patterns to a standard form."""
    words = text.split()
    converted_words = []

    pattern_mappings = {
        'triple a': 'aaa',
        'double a': 'aa',
        'single a': 'a',
        'triple b': 'bbb',
        'double b': 'bb',
        'triple c': 'ccc',
        'double c': 'cc',
        'aaa': 'aaa',
        'aa': 'aa',
        'bbb': 'bbb',
        'bb': 'bb',
        'ccc': 'ccc',
        'cc': 'cc',
    }

    i = 0
    while i < len(words):
        if i < len(words) - 1:
            two_word = words[i] + ' ' + words[i + 1]
            if two_word in pattern_mappings:
                converted_words.append(pattern_mappings[two_word])
                i += 2  
                continue

        word = words[i]
        if word in pattern_mappings:
            converted_words.append(pattern_mappings[word])
        else:
            converted_words.append(word)
        i += 1

    return ' '.join(converted_words)


def normalize_text(text):
    """Simple text normalization without hardcoded patterns."""
    text = str(text).lower().strip()

    cleaned = []
    for char in text:
        if char.isalnum() or char.isspace():
            cleaned.append(char)
        else:
            cleaned.append(' ')  
    text = ''.join(cleaned)

    text = handle_number_letter_patterns(text)

    text = ' '.join(text.split())

    return text


def detect_abbreviation_match(short_word, long_words):
    """
    Dynamically detect if a short word might be an abbreviation of longer words.
    Returns a confidence score (0.0 to 1.0).
    """
    if len(short_word) < 2:
        return 0.0

    scores = []

    # Pattern 1: First letters of words (NYC = New York City)
    if len(long_words) >= len(short_word):
        first_letters = ''.join(word[0] for word in long_words if word)
        if len(first_letters) >= len(short_word) and first_letters[:len(short_word)] == short_word:
            scores.append(0.9)

    # Pattern 2: Consonant abbreviation (LA could be Los Angeles)
    consonants = ''.join(c for word in long_words for c in word if c not in 'aeiou')[
        :len(short_word)]
    if consonants == short_word:
        scores.append(0.7)

    # Pattern 3: Substring match within longer text
    full_text = ' '.join(long_words)
    if short_word in full_text:
        if f' {short_word} ' in f' {full_text} ':
            scores.append(0.8)
        else:
            scores.append(0.6)

    return max(scores) if scores else 0.0


def calculate_abbreviation_bonus(tokens1, tokens2):
    """Calculate bonus for potential abbreviation matches between token sets."""
    max_bonus = 0.0

    list1 = list(tokens1)
    list2 = list(tokens2)

    for token1 in list1:
        if len(token1) <= 4:  
            for token2 in list2:
                if len(token2) > len(token1):
                    score = detect_abbreviation_match(token1, [token2])
                    max_bonus = max(max_bonus, score * 0.15)

            long_tokens2 = [t for t in list2 if len(
                t) >= 3]  
            if len(long_tokens2) >= 2:  
                score = detect_abbreviation_match(token1, long_tokens2)
                max_bonus = max(max_bonus, score * 0.25)

    # Reverse check
    for token2 in list2:
        if len(token2) <= 4:  
            for token1 in list1:
                if len(token1) > len(token2):
                    score = detect_abbreviation_match(token2, [token1])
                    max_bonus = max(max_bonus, score * 0.15)

            long_tokens1 = [t for t in list1 if len(t) >= 3]
            if len(long_tokens1) >= 2:
                score = detect_abbreviation_match(token2, long_tokens1)
                max_bonus = max(max_bonus, score * 0.25)

    return max_bonus


def calculate_edit_distance(s1, s2):
    """Calculate normalized edit distance between two strings."""
    if not s1:
        return 0.0 if not s2 else 1.0
    if not s2:
        return 1.0

    len1, len2 = len(s1), len(s2)

    dist = [[0] * (len2 + 1) for _ in range(len1 + 1)]

    for i in range(len1 + 1):
        dist[i][0] = i
    for j in range(len2 + 1):
        dist[0][j] = j

    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            if s1[i-1] == s2[j-1]:
                dist[i][j] = dist[i-1][j-1]
            else:
                dist[i][j] = 1 + min(
                    dist[i-1][j],    
                    dist[i][j-1],    
                    dist[i-1][j-1]   
                )

    max_len = max(len1, len2)
    return 1.0 - (dist[len1][len2] / max_len)


def token_similarity(str1, str2):
    """Calculate token-based similarity (word-level matching)."""
    tokens1 = set(str1.lower().split())
    tokens2 = set(str2.lower().split())

    if not tokens1 or not tokens2:
        return 0.0

    # Calculate Jaccard similarity
    intersection = tokens1 & tokens2
    union = tokens1 | tokens2

    if not union:
        return 0.0

    # Weighted by token importance (longer tokens are more important)
    weighted_intersection = sum(len(t) for t in intersection)
    weighted_union = sum(len(t) for t in union)

    return weighted_intersection / weighted_union if weighted_union > 0 else 0.0


def calculate_intent_completeness(user_tokens, system_tokens):
    """
    Universal principle: How completely does system match user's intent?
    Handles both exact matches and fuzzy matches (STT errors).
    """
    if not user_tokens:
        return 0.0
        
    user_intent = set(user_tokens)
    system_features = set(system_tokens)
    
    # 1. Exact token matches (high confidence)
    exact_matches = user_intent & system_features
    exact_coverage = len(exact_matches) / len(user_intent)
    
    # 2. Fuzzy token matches for remaining unmatched tokens
    unmatched_user = user_intent - exact_matches
    unmatched_system = system_features - exact_matches
    
    fuzzy_matches = 0
    for user_token in unmatched_user:
        best_fuzzy_score = 0.0
        for system_token in unmatched_system:
            # Check if they're similar (STT errors, typos)
            if len(user_token) >= 3 and len(system_token) >= 3:
                fuzzy_score = SequenceMatcher(None, user_token, system_token).ratio()
                best_fuzzy_score = max(best_fuzzy_score, fuzzy_score)
        
        # If fuzzy similarity is high, count it as a partial match
        if best_fuzzy_score >= 0.75:  # 75% character similarity for STT errors
            fuzzy_matches += 1
    
    # Combined coverage: exact matches + fuzzy matches
    total_matches = len(exact_matches) + fuzzy_matches
    combined_coverage = total_matches / len(user_intent)
    
    return min(1.0, combined_coverage)

def calculate_information_density_penalty(user_tokens, system_tokens):
    """
    Universal principle: Penalize information the user didn't ask for.
    More specific = higher penalty for irrelevant additions.
    """
    user_set = set(user_tokens)
    system_set = set(system_tokens)
    
    # Find tokens in system that user never mentioned
    extra_tokens = system_set - user_set
    
    if not extra_tokens:
        return 0.0  # No penalty for exact matches
    
    # Information theory: extra information reduces match quality
    # More user specificity = higher penalty for extra features
    user_specificity = len(user_tokens)  # More specific queries are less tolerant
    
    # Calculate penalty based on information dilution
    extra_ratio = len(extra_tokens) / len(system_tokens)
    specificity_multiplier = min(user_specificity / 3.0, 2.0)  # Cap at 2x
    
    penalty = extra_ratio * specificity_multiplier * 0.3
    
    return min(penalty, 0.6)  # Max 60% penalty

def calculate_semantic_precision(user_tokens, system_tokens):
    """
    Universal principle: Reward precise semantic matching.
    Longer/rarer tokens get higher weight as they carry more information.
    """
    user_set = set(user_tokens)
    system_set = set(system_tokens)
    
    # Find exactly matching tokens
    exact_matches = user_set & system_set
    
    if not exact_matches:
        return 0.0
    
    # Weight tokens by information content (length as proxy for rarity/importance)
    total_info_content = sum(len(token) for token in user_set)
    matched_info_content = sum(len(token) for token in exact_matches)
    
    if total_info_content == 0:
        return 0.0
    
    precision_score = matched_info_content / total_info_content
    
    return precision_score

def calculate_similarity(str1, str2):
    """
    Universal intent-based similarity calculation.
    Works for infinite edge cases using information theory principles.
    """
    # Basic normalization
    norm1 = normalize_text(str1)
    norm2 = normalize_text(str2)

    # Quick exact match check
    if norm1 == norm2:
        return 1.0

    user_tokens = norm1.split()  # What user asked for
    system_tokens = norm2.split()  # What system has

    # UNIVERSAL ALGORITHMIC PRINCIPLES (no hardcoded lists)

    # 1. INTENT COMPLETENESS - Does system satisfy user's intent?
    intent_score = calculate_intent_completeness(user_tokens, system_tokens)
    
    # 2. SEMANTIC PRECISION - How precisely do they match?
    precision_score = calculate_semantic_precision(user_tokens, system_tokens)
    
    # 3. INFORMATION DENSITY PENALTY - Penalize irrelevant extras
    density_penalty = calculate_information_density_penalty(user_tokens, system_tokens)
    
    # 4. Fuzzy matching for STT errors (character-level)
    char_sim = SequenceMatcher(None, norm1, norm2).ratio()
    
    # 5. Edit distance for typos
    edit_sim = calculate_edit_distance(norm1, norm2)
    
    # 6. Dynamic abbreviation handling
    abbreviation_bonus = calculate_abbreviation_bonus(set(user_tokens), set(system_tokens))

    # WEIGHTED COMBINATION - Prioritize intent satisfaction
    # High weight on intent matching for precise queries
    user_specificity = len(user_tokens)
    
    if user_specificity >= 4:  # Specific query - strict matching
        weights = {
            'intent': 0.50,     # User specified what they want
            'precision': 0.30,  # Exact token matching
            'char': 0.10,       # Character similarity for STT
            'edit': 0.10        # Edit distance for typos
        }
    else:  # General query - more flexible
        weights = {
            'intent': 0.35,
            'precision': 0.25,
            'char': 0.20,
            'edit': 0.20
        }

    base_score = (
        weights['intent'] * intent_score +
        weights['precision'] * precision_score +
        weights['char'] * char_sim +
        weights['edit'] * edit_sim
    )

    # Apply universal bonuses and penalties
    final_score = base_score + abbreviation_bonus - density_penalty

    # Ensure score is between 0 and 1
    return min(1.0, max(0.0, final_score))


def find_best_match(search_term, candidates, threshold=0.70):
    """
    Find the best matching candidate with decisive intent-based matching.
    Only shows multiple options when genuinely ambiguous.

    Args:
        search_term: The term to search for
        candidates: List of tuples (index, data_dict) where data_dict has 'name' field
        threshold: Minimum similarity score to consider a match (default 0.70)

    Returns:
        Tuple of (best_match, high_confidence_matches, all_matches_with_scores)
    """
    if not candidates:
        return None, [], []
        
    matches_with_scores = []

    for idx, data in candidates:
        name = data.get("name", "")
        score = calculate_similarity(search_term, name)
        matches_with_scores.append((score, idx, data))

    # Sort by score (highest first), then by index for stability
    matches_with_scores.sort(reverse=True, key=lambda x: (x[0], -x[1]))

    if not matches_with_scores or matches_with_scores[0][0] < threshold:
        return None, [], matches_with_scores

    top_score = matches_with_scores[0][0]
    best_match = (matches_with_scores[0][1], matches_with_scores[0][2])

    # DECISIVE MATCHING LOGIC - avoid showing multiple options unless truly ambiguous
    
    # Check if there's a clear winner
    if len(matches_with_scores) == 1:
        # Only one candidate
        return best_match, [best_match], matches_with_scores
    
    # Check for significant score gap (clear winner)
    second_best_score = matches_with_scores[1][0] if len(matches_with_scores) > 1 else 0.0
    score_gap = top_score - second_best_score
    
    # If top match significantly outscores others, it's a clear winner
    if score_gap >= 0.15:  # 15% gap indicates clear preference
        return best_match, [best_match], matches_with_scores
    
    # Check if top match has very high confidence (intent fully satisfied)
    if top_score >= 0.90:  # Very high confidence - likely exact match
        return best_match, [best_match], matches_with_scores
    
    # Check for true duplicates (same name, similar scores)
    top_candidates = [
        (idx, data) for score, idx, data in matches_with_scores
        if score >= threshold and abs(score - top_score) < 0.05  # Within 5% of top score
    ]
    
    if len(top_candidates) > 1:
        # Check if they're actually the same item (true duplicates)
        names = [data.get("name", "").lower().strip() for _, data in top_candidates]
        unique_names = set(names)
        
        if len(unique_names) == 1:
            # True duplicates - show all instances
            return best_match, top_candidates, matches_with_scores
        else:
            # Multiple different items with similar scores - genuinely ambiguous
            return best_match, top_candidates, matches_with_scores
    
    # Single clear match
    return best_match, [best_match], matches_with_scores
