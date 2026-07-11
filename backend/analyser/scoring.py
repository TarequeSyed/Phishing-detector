def combine_scores(heuristic, url, llm):
    """
    Combine all the scores to get uniformed result.
    """
    # Use max() so that if any of the three analysis channels detects a severe threat,
    # it is not diluted/hidden by the other channels.
    final_score = max(heuristic, url, llm)

    if final_score > 100:
        final_score = 100
    
    return int(final_score)