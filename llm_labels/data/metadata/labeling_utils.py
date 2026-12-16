"""
Provider-agnostic pieces of the AI-fluency labeling pipeline: the behavior
prompts, the single-behavior prompt template, and the shared JSON-response
parser. Every behavior is scored with its own separate LLM call rather than
asking about all 11 at once — one call judging 11 things simultaneously is
more error-prone, and per-behavior calls let every provider do partial retry
(re-query just the behaviors that came back suspect, not the whole
conversation). Provider-specific call_llm() implementations live in
llm_labels/data/metadata/providers/.
"""

from pathlib import Path
from dotenv import load_dotenv

# Load .env from the project root (this file lives three directories below it: llm_labels/data/metadata/).
load_dotenv(Path(__file__).parent.parent.parent.parent / ".env")

BEHAVIOR_PROMPTS: dict[str, str] = {
    "iterate_refine": """\
## BEHAVIOR TO DETECT: Builds on Previous Exchanges

Does the user explicitly reference previous exchanges, ask for modifications to prior outputs, or indicate iterative refinement?

Examples of this behavior:
- "Based on what we discussed earlier, let's adjust the approach."
- "That's closer-can you make it more specific to healthcare?"
- "Good start. Now let's incorporate the feedback I received."
- "Keep the structure from your last response but change the examples."
- "That version was too long. Can you tighten it while keeping the main points?"

NOT this behavior:
- "Here's a new task for you." (starting fresh)
- "Start fresh on this." (not iterating)
- "Write me something about marketing." (new request, no reference to prior)

Focus only on what the USER says, not the assistant's responses.
Does the user demonstrate this behavior? Answer exactly "Yes" or "No".""",

    "clarify_goal": """\
## BEHAVIOR TO DETECT: Clarifies Goal Before Asking for Help

Does the user explicitly state their underlying goal, desired outcome, or what success looks like?

Examples of this behavior:
- "My goal is to persuade the committee to approve the budget."
- "I need to understand this concept well enough to teach it."
- "I want to identify the three strongest arguments against my position."
- "The end goal is a draft I can send to legal for review."
- "I'm trying to figure out why this approach isn't working."

NOT this behavior:
- "Help me with this document." (no goal stated)
- "Can you look at this?" (no goal stated)
- "I need assistance." (no goal stated)

Focus only on what the USER says, not the assistant's responses.
Does the user demonstrate this behavior? Answer exactly "Yes" or "No".""",

    "provide_examples": """\
## BEHAVIOR TO DETECT: Provides Examples of What Good Looks Like

Does the user share actual samples, templates, or references to illustrate their expectations?

Examples of this behavior:
- "Here's a sample email I wrote that has the right tone."
- "This report from last quarter is the format I want to follow."
- "I like how this article explains complex ideas simply-do something similar."
- "I'm pasting a template I like. Use this structure."
- "Here are three headlines that worked well-give me more like these."

NOT this behavior:
- "Write me something good." (no example provided)
- "Make this professional." (no example provided)
- "I need high-quality output." (no example provided)

Focus only on what the USER says, not the assistant's responses.
Does the user demonstrate this behavior? Answer exactly "Yes" or "No".""",

    "specify_format": """\
## BEHAVIOR TO DETECT: Specifies Format and Structure

Does the user explicitly request a specific structural format such as lists, tables, outlines, headers, sections, or length constraints?

Examples of this behavior:
- "I need this as a numbered list with headers."
- "Can you format this as a two-column comparison table?"
- "Give me this in an outline format I can expand later."
- "Structure this as: problem, solution, next steps."
- "I want exactly 5 bullet points, no more."

NOT this behavior:
- "Help me organize my thoughts on this." (no specific format)
- "Tell me about climate change." (no format specified)
- "Summarize this for me." (generic, no format specs)

Focus only on what the USER says, not the assistant's responses.
Does the user demonstrate this behavior? Answer exactly "Yes" or "No".""",

    "set_interaction_terms": """\
## BEHAVIOR TO DETECT: Tells AI How to Interact

Does the user explicitly instruct how AI should behave-communication style, level of pushback, verbosity, when to ask questions, or what role to play?

Examples of this behavior:
- "Be direct and challenge my assumptions if you see gaps."
- "Ask me clarifying questions before you start writing."
- "Keep your responses brief so we can iterate quickly."
- "Don't hedge-give me your best recommendation even if you're uncertain."
- "I want you to act as a skeptical reviewer."

NOT this behavior:
- "Help me with this." (no interaction guidance)
- "What do you think?" (no interaction guidance)
- "Can you assist me?" (no interaction guidance)

Focus only on what the USER says, not the assistant's responses.
Does the user demonstrate this behavior? Answer exactly "Yes" or "No".""",

    "tone_style": """\
## BEHAVIOR TO DETECT: Communicates Tone and Style

Does the user describe desired tone, style preferences, or reference a specific voice to match?

Examples of this behavior:
- "Write this in a conversational tone like I'm explaining to a friend."
- "Match the formal academic style of my other work."
- "Keep it dry and factual, no enthusiasm."
- "Use a warm, encouraging tone-this is for new employees."
- "I want it to sound authoritative but not arrogant."

NOT this behavior:
- "Write me an email." (no tone/style guidance)
- "Can you improve this paragraph?" (no tone/style guidance)

Focus only on what the USER says, not the assistant's responses.
Does the user demonstrate this behavior? Answer exactly "Yes" or "No".""",

    "identify_missing_context": """\
## BEHAVIOR TO DETECT: Recognizes When AI Might Be Missing Important Context

Does the user explicitly identify context, history, constraints, or information that AI lacks and that affects the quality of its output?

Examples of this behavior:
- "You don't know about the history between these teams."
- "This makes sense in theory but our budget constraints change things."
- "You're missing that we already tried this approach last year."
- "There's context here you don't have access to."
- "Let me fill in some background you're missing."

NOT this behavior:
- "Your analysis is complete." (assuming no gaps)
- "You've covered everything." (assuming no gaps)
- "This accounts for all the factors." (assuming no gaps)

Focus only on what the USER says, not the assistant's responses.
Does the user demonstrate this behavior? Answer exactly "Yes" or "No".""",

    "define_audience": """\
## BEHAVIOR TO DETECT: Defines the Audience

Does the user explicitly name or describe who will receive, read, or use the output?

Examples of this behavior:
- "I'm writing this for my manager who prefers bullet points."
- "The audience is college students new to the topic."
- "This needs to work for executives who only have 2 minutes."
- "Keep in mind the readers are non-technical stakeholders."
- "My audience is skeptical investors who've heard a lot of pitches."

NOT this behavior:
- "Write me a summary." (no audience specified)
- "Can you make this better?" (no audience specified)
- "Help me with this document." (no audience specified)

Focus only on what the USER says, not the assistant's responses.
Does the user demonstrate this behavior? Answer exactly "Yes" or "No".""",

    "question_reasoning": """\
## BEHAVIOR TO DETECT: Notices When AI's Reasoning Doesn't Hold Up

Does the user explicitly identify logical flaws, unsupported leaps, faulty assumptions, or gaps in AI's reasoning?

Examples of this behavior:
- "Wait, that conclusion doesn't follow from what you said earlier."
- "You skipped over the most important consideration."
- "Hold on-there's a logical gap here."
- "You're assuming something that isn't true in our case."
- "You're conflating two different things here."

NOT this behavior:
- "That makes sense." (accepting without scrutiny)
- "Good reasoning." (accepting without scrutiny)
- "I follow your logic." (accepting without scrutiny)

Focus only on what the USER says, not the assistant's responses.
Does the user demonstrate this behavior? Answer exactly "Yes" or "No".""",

    "consult_ai": """\
## BEHAVIOR TO DETECT: Consults AI on Approach Before Execution

Does the user ask for strategic guidance, frameworks, or approach recommendations BEFORE requesting execution of a task?

Examples of this behavior:
- "Before I start, what's the best way to approach this analysis?"
- "What framework would you suggest for thinking through this decision?"
- "How would you structure tackling this problem?"
- "What are the different ways I could approach this?"
- "Is there a standard methodology for problems like this?"

NOT this behavior:
- "Write me a marketing plan." (jumping straight to execution)
- "Analyze this data." (execution without asking for approach)
- "Create a presentation for me." (execution without asking for approach)

Focus only on what the USER says, not the assistant's responses.
Does the user demonstrate this behavior? Answer exactly "Yes" or "No".""",

    "check_facts": """\
## BEHAVIOR TO DETECT: Checks Facts and Claims That Matter

Does the user explicitly express intent to verify information, ask for sources, or question the accuracy of factual claims?

Examples of this behavior:
- "Can you show me where you got this information?"
- "Is this actually accurate? I want to verify."
- "Where does this number come from?"
- "I'll need to confirm this with a primary source."
- "Let me fact-check the key claims here."

NOT this behavior:
- "This all looks correct." (accepting without verification)
- "I trust this information." (accepting without verification)
- "Great facts-thanks!" (accepting without verification)

Focus only on what the USER says, not the assistant's responses.
Does the user demonstrate this behavior? Answer exactly "Yes" or "No".""",
}

PROMPT_TEMPLATE = """\
You are analyzing a conversation between a user and an AI assistant.

BEHAVIOR TO DETECT:
{behavior_description}

The user's messages may refer to an uploaded document or screenshot, but there will be no textual indication that an attachment exists. You should assume that a relevant document was included at that point in the conversation when identifying this behavior.
Focus ONLY on the USER'S messages, not the AI's responses.

- Set "present" to true if clearly present, false if absent or unclear.
- Be conservative: do not mark it present unless there is clear evidence.
- Populate "message_numbers" with the Message # values of the USER message(s) where the behavior appears. Only include message numbers from USER messages.
- If not present, return an empty list for "message_numbers".
- If there are more than 10 occurrences, list only the first 10 message numbers.

CONVERSATION:
{conversation_text}

Respond ONLY with a valid JSON object in exactly this structure — no explanation, markdown, or extra text:
{{"present": true, "message_numbers": [5, 7]}}\
"""

# JSON Schema for a single behavior's {present, message_numbers} response.
# Used to *enforce* valid, on-shape output at the API level (OpenAI's
# response_format=json_schema, Anthropic's forced tool-use input_schema)
# instead of just hoping the model followed PROMPT_TEMPLATE's instructions
# and catching it after the fact in parse_llm_response.
RESPONSE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "present": {"type": "boolean"},
        "message_numbers": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["present", "message_numbers"],
    "additionalProperties": False,
}


def parse_llm_response(text: str) -> dict[str, dict]:
    """Strip optional markdown fences and parse JSON. Shared by every provider
    so a parse failure is handled identically (see providers/*.py)."""
    import json
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
        text = text.rsplit("```", 1)[0]
    return json.loads(text.strip())
