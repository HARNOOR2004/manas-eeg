import numpy as np

# ----------------------------
# VAD → 9-class Emotion Mapping
# ----------------------------
# Classes: happy, pleased, relaxed, excited, calm, neutral, distressed, miserable, depressed

def vad_to_emotion(valence, arousal, dominance):
    """
    Maps valence, arousal, dominance scores (1–9) to one of 9 discrete emotions.

    Returns:
        emotion (str): One of the 9 emotion categories.
    """
    # Normalize to [0, 1] range
    v, a, d = valence / 9, arousal / 9, dominance / 9

    # ✅ First priority: check for neutral
    if 0.4 <= v <= 0.6 and 0.4 <= a <= 0.6 and 0.4 <= d <= 0.6:
        return "neutral"

    if v >= 0.5 and a >= 0.5 and d >= 0.5:
        return "happy"
    elif v >= 0.5 and a < 0.5 and d >= 0.5:
        return "pleased"
    elif v >= 0.5 and a < 0.5 and d < 0.5:
        return "relaxed"
    elif v >= 0.5 and a >= 0.5 and d < 0.5:
        return "excited"
    elif v < 0.5 and a < 0.5 and d >= 0.5:
        return "calm"
    elif v < 0.5 and a >= 0.5 and d >= 0.5:
        return "distressed"
    elif v < 0.5 and a >= 0.5 and d < 0.5:
        return "miserable"
    elif v < 0.5 and a < 0.5 and d < 0.5:
        return "depressed"
    else:
        return "neutral"  # fallback if nothing matches


# ----------------------------
# Label Assignment for Full Dataset
# ----------------------------
def assign_emotions_to_dataframe(df):
    """
    Adds a new column `emotion` to the DataFrame using VAD → emotion mapping.

    Args:
        df (pd.DataFrame): must contain columns valence, arousal, dominance

    Returns:
        pd.DataFrame with `emotion` column added
    """
    df = df.copy()
    df['emotion'] = df.apply(
        lambda row: vad_to_emotion(row['valence'], row['arousal'], row['dominance']), axis=1
    )
    return df
