"""
The examples that quoted student messages are withheld in this public copy; the labelers saw them.

Request-type category descriptions for the JARVIS-score classifier (see
04_calculate_JARVIS_score.py). Mirrors labeling_utils.BEHAVIOR_PROMPTS'
structure and is used the same way — one separate LLM call per category,
asking whether a user request in that category appears anywhere in the
conversation.

REQUEST_TYPE_PROMPTS' 16 categories (edit this dict to add/remove/rename a
category — 04_calculate_JARVIS_score.py picks up its category list directly
from these keys, nothing else needs to change).
"""

PROMPT_TEMPLATE = """\
You are analyzing a conversation between a user and an AI assistant.

{behavior_description}

The user's messages may refer to an uploaded document or screenshot, but there will be no textual indication that an attachment exists. You should assume that a relevant document was included at that point in the conversation when identifying this category.
Focus ONLY on the USER'S messages, not the AI's responses.

- Set "present" to true if the user makes a request that clearly falls into this category, false if absent or unclear.
- Be conservative: do not mark it present unless there is clear evidence.
- Populate "message_numbers" with the Message # values of the USER message(s) where a request in this category appears. Only include message numbers from USER messages.
- If not present, return an empty list for "message_numbers".
- If there are more than 10 occurrences, list only the first 10 message numbers.

CONVERSATION:
{conversation_text}

Respond ONLY with a valid JSON object in exactly this structure — no explanation, markdown, or extra text:
{{"present": true, "message_numbers": [5, 7]}}\
"""

REQUEST_TYPE_PROMPTS: dict[str, str] = {
    "clarification": """\
## BEHAVIOR TO DETECT: Asks Clarification Questions
Does the user ask the assistant to explain, define, or elaborate on something specific that the assistant previously said or produced in the conversation?
The question must reference a specific element of the assistant's prior output (a term, value, recommendation, step, or claim) rather than introducing a new task or asking a standalone general knowledge question.

Examples of this behavior:
"[example withheld: student message]" (asking to define a term the assistant used)
"[example withheld: student message]" (asking about a variable in an equation the assistant gave)
"[example withheld: student message]" (asking for justification of a prior recommendation)
"[example withheld: student message]" (asking to disambiguate values from prior output)
"[example withheld: student message]" (seeking resolution of an apparent contradiction with a prior statement)

NOT this behavior:
"[example withheld: student message]" as an opening message (standalone knowledge question with no prior assistant content to clarify)
"[example withheld: student message]" (reformatting request)
"[example withheld: student message]" + pasted software error log (asking about external content, not the assistant's words)
"[example withheld: student message]" (challenge/correction without asking for explanation)


Focus only on what the USER says, not the assistant's responses.""",

    "troubleshooting_question": """\
## BEHAVIOR TO DETECT: Asks Troubleshooting Questions
Does the user ask the assistant to diagnose or explain why something is going wrong? For example, asking about a software error, a failed simulation, unexpected results, or a tool/process not behaving as expected.
The user must be seeking help understanding or resolving a problem, failure, or unexpected behavior, typically by sharing an error message, warning, failed output, or description of the malfunction.

Examples of this behavior:
"[example withheld: student message]" + pasted solver output showing FAILED status (asking to diagnose a failed run)
"[example withheld: student message]" + pasted log file (asking for the cause of a failure)
"[example withheld: student message]" (questioning unexpected results)
"[example withheld: student message]" (sharing an error for help resolving it)
"[example withheld: student message]" (describing a malfunction to be diagnosed)

NOT this behavior:
"[example withheld: student message]" (asking for next steps, nothing is broken)
"[example withheld: student message]" (asking for guidance on a choice, not diagnosing a problem)
"[example withheld: student message]" (requesting verification without reporting a malfunction)
"[example withheld: student message]" (sanity-checking a design value, not reporting something going wrong)
"[example withheld: student message]" (reporting resolution, not asking for diagnosis)


Focus only on what the USER says, not the assistant's responses.""",

    "definition_request": """\
## BEHAVIOR TO DETECT: Asks Definition Questions
Does the user ask a factual, retrieval-style question? For example, they ask what something is, what a term means, or for general reference information. This is similar to what they might type into a search engine.
These are standalone knowledge lookups (definitions, properties, explanations of concepts) that don't depend on the assistant's prior output and don't request design work or file edits.

Examples of this behavior:
"[example withheld: student message]" (asking to define a component)
"[example withheld: student message]" (asking to define a unit)
"[example withheld: student message]" (looking up a factual property)
"[example withheld: student message]" (asking how a concept works)

NOT this behavior:
"[example withheld: student message]" (clarifying the assistant's prior output, not a standalone lookup)
"[example withheld: student message]" (requesting design work)
"[example withheld: student message]" (requesting a calculation)
"[example withheld: student message]" + error log (troubleshooting, not knowledge retrieval)
"[example withheld: student message]" (asking for a judgment/recommendation, not a fact)

Focus only on what the USER says, not the assistant's responses.""",

    "rule_interpretation_question": """\
## BEHAVIOR TO DETECT: Asks Rule Interpretation Questions
Does the user ask how a specific rule, limit, or definition from the design requirements should be interpreted or applied. For example, resolving ambiguity in what a rule means, whether something counts under a rule, or which of multiple readings is correct?
This is narrower than general requirement questions. The user must be probing the meaning or application of a stated rule (e.g., how a limit is measured, what qualifies under a definition, whether their situation complies), not simply asking what the requirements contain or what a deliverable is.

Examples of this behavior:
"[example withheld: student message]" (asking which reading of a specified value is correct)
"[example withheld: student message]" (asking how a deliverable rule applies to their situation)
"[example withheld: student message]" (asking how strictly a stated value should be applied)

NOT this behavior:
"[example withheld: student message]" (asking to define a unit, not interpret a rule's application)
"[example withheld: student message]" (asking for preparation guidance, not interpretation of a specific rule)
"[example withheld: student message]" (checking the assistant's comprehension, not resolving rule ambiguity)
"[example withheld: student message]" (using requirements as input to a task, not questioning them)
"[example withheld: student message]" (technical question unrelated to the rules)

Focus only on what the USER says, not the assistant's responses.""",

    "requirement_clarification": """\
## BEHAVIOR TO DETECT: Asks Requirement Clarification Questions
Does the user ask a specific question about the design requirements, assignment deliverables, scoring criteria, safety boundaries, or rules of the engineering problem?
The question must seek to understand or interpret what the requirements themselves mean or demand (e.g., a term, limit, deliverable, or rule from the assignment/competition documents), rather than asking how to design something, requesting new work, or clarifying the assistant's own explanations.

Examples of this behavior:
"[example withheld: student message]" (asking to interpret a stated requirement)
"[example withheld: student message]" (asking to interpret a deliverable)
"[example withheld: student message]" (asking what a deliverable requirement is asking for)

NOT this behavior:
"[example withheld: student message]" (general knowledge question, not about the requirements)
"[example withheld: student message]" (design guidance question, not interpretation of a requirement)
"[example withheld: student message]" (clarifying the assistant's prior output, not the requirements)
"[example withheld: student message]" (task request)
"[example withheld: student message]" (stating requirements as context, not asking about them)
""",

    "code_generation_request": """\
## BEHAVIOR TO DETECT: Requests Code Generation From Scratch
Does the user ask the assistant to write new code? For example, generation of a script, function, program, or tool that doesn't yet exist in the conversation.
The request must be for creating new code from scratch, not modifying existing code, debugging errors, or asking conceptual questions about programming.

Examples of this behavior:
"[example withheld: student message]" (requesting a new script)
"[example withheld: student message]" (requesting new plotting code)
"[example withheld: student message]" (requesting new visualization code)
"[example withheld: student message]" (requesting a new calculation script modeled on shared math)
"[example withheld: student message]" (requesting new analysis code)

NOT this behavior:
"[example withheld: student message]" (modifying existing code)
"[example withheld: student message]" + pasted function (modifying existing code)
"[example withheld: student message]" (asking for explanation of code)
"[example withheld: student message]" + solver output (troubleshooting, not code creation)
"[example withheld: student message]" (asking about usage of existing code)

Focus only on what the USER says, not the assistant's responses.""",

    "code_modification_request": """\
## BEHAVIOR TO DETECT: Makes Code Modification Requests
Does the user ask the assistant to update, edit, fix, or rewrite code that already exists? This behavior can be about code the user has shared or code the assistant previously generated.
The request must be about changing existing code (modifying parameters, fixing bugs, restructuring, extending functionality), not writing new code from scratch or asking conceptual questions about code.

Examples of this behavior:
"[example withheld: student message]" (requesting cleanup of existing code)
"[example withheld: student message]" + pasted setup scripts (asking for updated versions of existing code)
"[example withheld: student message]" + pasted function (asking for specific edits to shared code)
"[example withheld: student message]" (requesting specific changes to an existing script)

NOT this behavior:
"[example withheld: student message]" (requesting new code from scratch)
"[example withheld: student message]" + pasted code (asking for explanation, not modification)
"[example withheld: student message]" + error log (troubleshooting a run, not requesting code edits)
"[example withheld: student message]" (new code generation request)
"[example withheld: student message]" (verification question about correctness, not a code change)

Focus only on what the USER says, not the assistant's responses.""",

    "software_capability_question": """\
## BEHAVIOR TO DETECT: Asks Software Capability Questions
Does the user ask whether something is possible within a specific software tool, or what a software tool can do? This behavior can be about features, functions, limitations, or supported workflows of programs like CAD tools, simulation software, or analysis packages.
The question must be about the software's capabilities themselves (can it do X, does it support Y), not how to perform a known operation step-by-step, not diagnosing errors, and not general engineering questions.

Examples of this behavior:
"[example withheld: student message]" (asking if a capability exists in the software)
"[example withheld: student message]" (asking what the software can model)
"[example withheld: student message]" (asking about the software's scope)
"[example withheld: student message]" (asking whether the tool supports a specific output)
"[example withheld: student message]" (asking which tool is capable of an operation)

NOT this behavior:
"[example withheld: student message]" (asking how to perform an operation, not whether it's possible)
"[example withheld: student message]" + screenshot (asking for guidance on a specific choice)
"[example withheld: student message]" + error log (troubleshooting)
"[example withheld: student message]" (borderline — asking for a general overview of tools rather than whether a specific capability exists; include only if you want tool-comparison questions in scope)
"[example withheld: student message]" (engineering question, not about software)

Focus only on what the USER says, not the assistant's responses.""",

    "calculation_request": """\
## BEHAVIOR TO DETECT: Makes Calculation Requests
Does the user ask the assistant to compute a specific numerical value, perform a calculation, or work through math for them? This behavior can be about single conversions, solving equations with given inputs, or multi-step engineering calculations.
The request must be for the assistant to produce a numerical result or worked math, not to explain a concept, write code that performs calculations, or verify already-completed work.

Examples of this behavior:
"[example withheld: student message]" (unit conversion request)
"[example withheld: student message]" (asking for a computed value from given inputs)
"[example withheld: student message]" (direct calculation request)
"[example withheld: student message]" (asking to redo a calculation with new inputs)
"[example withheld: student message]" (requesting a specific computed quantity)

NOT this behavior:
"[example withheld: student message]" (asking for the formula, not the computed result)
"[example withheld: student message]" (asking about the method, not requesting a computation)
"[example withheld: student message]" (requesting code, not a direct calculation)
"[example withheld: student message]" (verification of existing work)
"[example withheld: student message]" (sanity-check question, not a calculation request)

Focus only on what the USER says, not the assistant's responses.""",

    "parameter_estimation_request": """\
## BEHAVIOR TO DETECT: Makes Parameter Estimation Requests
Does the user ask the assistant to suggest, recommend, or estimate an appropriate value (or range of values) for a design parameter, material property, or operating condition? This behavior can be about what value to choose, what values are typical, or what range is reasonable for their application.
The request must be for the assistant to supply an appropriate value based on judgment or typical practice, not to compute a value from given inputs, not to explain what a parameter means, and not to verify a value the user already chose.

Examples of this behavior:
"[example withheld: student message]" (asking for typical values of a parameter)
"[example withheld: student message]" (asking what value is appropriate)
"[example withheld: student message]" (asking for an appropriate value for their design)
"[example withheld: student message]" (asking for a recommended parameter range)
"[example withheld: student message]" (asking for appropriate design values)

NOT this behavior:
"[example withheld: student message]" (computing a value from inputs, not estimating an appropriate one)
"[example withheld: student message]" (asking what a parameter means)
"[example withheld: student message]" (verifying a value the user already has)
"[example withheld: student message]" (unit conversion)
"[example withheld: student message]" (borderline — asking for a discrete material choice rather than a numerical parameter value; include only if material selection is in scope)

Focus only on what the USER says, not the assistant's responses.""",

    "result_interpretation_question": """\
## BEHAVIOR TO DETECT: Asks Result Interpretation Questions
Does the user ask the assistant to interpret what results mean, for example, simulation outputs, solver data, analysis reports, or measured values? This behavior can be about whether results are good or bad, what the numbers indicate, or what implications the results have for their design.
The request must be about making sense of results that already exist (shared output, data, or plots), not diagnosing why something failed, not requesting new calculations, and not asking for definitions of general concepts.

Examples of this behavior:
"[example withheld: student message]" + pasted stability analysis output (asking to evaluate results)
"[example withheld: student message]" (asking what the output means for their operating range)
"[example withheld: student message]" (asking for the implications of results)
"[example withheld: student message]" (asking to interpret plots)
"[example withheld: student message]" (asking what two output values represent)

NOT this behavior:
"[example withheld: student message]" + error log (diagnosing a failure, not interpreting valid results)
"[example withheld: student message]" (requesting a new calculation)
"[example withheld: student message]" (standalone definition question, not tied to specific results)
"[example withheld: student message]" (verification request)
"[example withheld: student message]" (requesting new analysis, not interpretation of existing output)

Focus only on what the USER says, not the assistant's responses.""",

    "modeling_question": """\
## BEHAVIOR TO DETECT: Asks Modeling Questions
Does the user ask about what mathematical or physical modeling choices appropriately describe their problem? This behavior can be about which equations apply, what assumptions are valid, which model type or analysis approach fits their situation, or how to mathematically represent a physical phenomenon.
The question must be about selecting or justifying a modeling approach (equations, assumptions, model fidelity, boundary conditions), not requesting a computed value, not asking for software how-to steps, and not asking for standalone definitions.

Examples of this behavior:
"[example withheld: student message]" (asking which form of the equation applies to their configuration)
"[example withheld: student message]" (asking which quantity correctly models their problem)
"[example withheld: student message]" (asking how to mathematically represent a physical effect)
"[example withheld: student message]" (asking about appropriate model discretization)

NOT this behavior:
"[example withheld: student message]" (requesting a computation, not a modeling choice)
"[example withheld: student message]" (factual lookup)
"[example withheld: student message]" (software how-to)
"[example withheld: student message]" + error log (troubleshooting)
"[example withheld: student message]" (asking for a parameter value, not a modeling approach)

Focus only on what the USER says, not the assistant's responses.""",

    "product_specification_query": """\
BEHAVIOR TO DETECT: Makes Product Specification Queries
Does the user ask about the specifications or properties of a specific product, material, or off-the-shelf component? This behavior can be about material properties (strength, density, temperature limits), component ratings, or the technical specs of a named commercial part.
The query must be about retrieving factual specification data for a specific product or material, not asking which product to choose, not asking for design parameter recommendations, and not asking to find/source products.

Examples of this behavior:
"[example withheld: student message]" (asking for material property data)
"[example withheld: student message]" (asking for specific material properties)
"[example withheld: student message]" (looking up a material property)
"[example withheld: student message]" (asking for property data on specific materials)
"[example withheld: student message]" + pasted spec sheet (asking about a specific product's specifications)

NOT this behavior:
"[example withheld: student message]" (asking for a selection recommendation, not spec data)
"[example withheld: student message]" (sourcing request)
"[example withheld: student message]" (parameter recommendation)
"[example withheld: student message]" (general definition, not product specs)
"[example withheld: student message]" (asking about price/purchasing, not technical specifications — include only if you want cost in scope)

Focus only on what the USER says, not the assistant's responses.""",

    "component_selection_request": """\
## BEHAVIOR TO DETECT: Makes Component Selection Requests
Does the user ask the assistant to recommend or help choose which component, material, or part to use for their design? This behavior can be about selecting between named options, asking what type of component fits their application, or requesting a recommendation for a specific part.
The request must be for a selection or recommendation among discrete options (which bearing, which material, which glow plug), not for numerical parameter values, not for spec data on an already-chosen product, and not for sourcing/purchasing links.

Examples of this behavior:
"[example withheld: student message]" (asking for a material selection)
"[example withheld: student message]" + presented options (asking to choose among alternatives)
"[example withheld: student message]" (asking for a component recommendation)
"[example withheld: student message]" (asking to select among component types)
"[example withheld: student message]" (asking which variant to choose)

NOT this behavior:
"[example withheld: student message]" (spec data query, not selection)
"[example withheld: student message]" (numerical parameter request)
"[example withheld: student message]" (sourcing request — include only if finding purchasable parts is in scope)
"[example withheld: student message]" (definition/knowledge question)
"[example withheld: student message]" (asking to recall a prior decision, not make a new selection)

Focus only on what the USER says, not the assistant's responses.""",

    "design_trade_off_question": """\
## BEHAVIOR TO DETECT: Asks Design Trade-off Questions
Does the user ask which of two or more potential designs, architectures, or approaches would be better? This behavior can be about comparing named alternatives, requesting pros and cons of competing options, or asking which choice scores/performs best.
The question must present or reference multiple design alternatives to be weighed against each other, not ask for a single recommendation without alternatives, not ask about component-level part selection, and not request general design guidance.

Examples of this behavior:
"[example withheld: student message]" (asking to compare two approaches)
"[example withheld: student message]" (weighing two design geometries)
"[example withheld: student message]" (requesting comparison of design options)
"[example withheld: student message]" (asking which of two designs is better)
"[example withheld: student message]" (asking to compare two architectures)

NOT this behavior:
"[example withheld: student message]" (component selection without competing design concepts)
"[example withheld: student message]" (open-ended design guidance, no alternatives given)
"[example withheld: student message]" (parameter request)
"[example withheld: student message]" (feasibility check on one design, not a comparison)
"[example withheld: student message]" (software input question)

Focus only on what the USER says, not the assistant's responses.""",

    "design_constraint_question": """\
## BEHAVIOR TO DETECT: Asks Design Constraint Questions
Does the user ask about the limitations of their current design, or what the feasible range of operation or geometry is? This behavior can be about how far a design can be pushed, what limits apply (thermal, structural, geometric), or whether a proposed value/condition is within acceptable bounds.
The question must be about identifying limits or feasibility of a design or operating condition, not comparing alternatives, not asking for recommended starting values, and not interpreting simulation results.

Examples of this behavior:
"[example withheld: student message]" (asking where the limit lies)
"[example withheld: student message]" (asking the feasible range for a design feature)
"[example withheld: student message]" (asking whether a value is within feasible bounds)
"[example withheld: student message]" (asking whether a configuration is feasible)
"[example withheld: student message]" (asking for the operable range of their design)

NOT this behavior:
"[example withheld: student message]" (trade-off comparison)
"[example withheld: student message]" (asking for recommended values, not limits of their design)
"[example withheld: student message]" + solver output (result interpretation)
"[example withheld: student message]" (interpreting a stated requirement, not their design's own limits)
"[example withheld: student message]" (calculation request)

Focus only on what the USER says, not the assistant's responses.""",

    "design_strategy_question": """\
## BEHAVIOR TO DETECT: Asks Design Strategy Questions
Does the user ask for advice on how they should design something, without providing a set of alternatives to compare? This behavior can be about how to approach a design task, what process or methodology to follow, or open-ended requests for design direction.
The question must be an open-ended request for design guidance or approach (how do I design X, how should I go about Y), not a choice among presented options, not a request for a specific numerical value, and not a step-by-step software how-to.

Examples of this behavior:
"[example withheld: student message]" (open-ended design guidance)
"[example withheld: student message]" (asking for the design approach)
"[example withheld: student message]" (asking for the methodology, not a value)
"[example withheld: student message]" (asking for the design process)
"[example withheld: student message]" (broad request for design direction)

NOT this behavior:
"[example withheld: student message]" (choosing between provided alternatives)
"[example withheld: student message]" (requesting a specific value)
"[example withheld: student message]" (software operation question)
"[example withheld: student message]" (question about existing design output)
"[example withheld: student message]" (borderline — mixes strategy with tool-specific workflow; include if broad process requests are in scope)

Focus only on what the USER says, not the assistant's responses.""",
}

# Splits REQUEST_TYPE_PROMPTS' 16 categories into two groups, based on who
# ends up making the actual choice:
#   DEFER_TO_AI_CATEGORIES — the user asks the AI to recommend, select, or
#     produce the thing itself (a parameter value, a component, a design
#     direction, a modeling approach, the code itself) — the AI's answer *is*
#     the choice, or close to it.
#   STUDENT_DECIDES_CATEGORIES — the AI provides information, computation,
#     diagnosis, or explanation that the student then uses to make their own
#     choice — the AI never proposes the decision itself.
#
# This is a judgment call made by reading each category's description above,
# not something the categories were originally designed to encode — a few are
# genuinely borderline:
#   - modeling_question was placed in DEFER_TO_AI because its description
#     explicitly asks about "modeling choices" and "which model type... fits"
#     — asking the AI to pick the approach, not just explain one.
#   - code_generation_request/code_modification_request are DEFER_TO_AI
#     because the AI produces the actual implementation (full of its own small
#     choices), not just information the student acts on.
#   - troubleshooting_question was kept in STUDENT_DECIDES: the AI helps
#     diagnose *what's wrong*, but the student still decides *what to do
#     about it* — arguably borderline if diagnosis itself feels like a choice.
# Reclassify freely if these calls don't match your intent — nothing else in
# the pipeline depends on this split except scripts that explicitly import it.

DEFER_TO_AI_CATEGORIES: list[str] = [
    "parameter_estimation_request",
    "component_selection_request",
    "design_trade_off_question",
    "design_strategy_question",
    "modeling_question",
    "code_generation_request",
    "code_modification_request",
]

STUDENT_DECIDES_CATEGORIES: list[str] = [
    "clarification",
    "troubleshooting_question",
    "definition_request",
    "rule_interpretation_question",
    "requirement_clarification",
    "software_capability_question",
    "calculation_request",
    "result_interpretation_question",
    "product_specification_query",
    "design_constraint_question",
]

assert set(DEFER_TO_AI_CATEGORIES) | set(STUDENT_DECIDES_CATEGORIES) == set(REQUEST_TYPE_PROMPTS), \
    "DEFER_TO_AI_CATEGORIES/STUDENT_DECIDES_CATEGORIES must partition every key in REQUEST_TYPE_PROMPTS"
