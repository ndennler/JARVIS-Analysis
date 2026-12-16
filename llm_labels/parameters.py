"""Program dates used by the pipeline."""
import pandas as pd

PROGRAM_START = pd.Timestamp("2026-01-05")  # week = (date - PROGRAM_START).days // 7 + 1
POST_CHALLENGE_DEADLINE = pd.Timestamp("2026-01-31")  # conversations from this day on are outside the paper's scope
