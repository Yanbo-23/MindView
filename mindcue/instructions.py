"""Read camera actions and object references from MindView instructions."""

import re
from dataclasses import dataclass

SEMANTIC_TASKS = {
    "anchor_guided_relative_repositioning",
    "loc-re-facing",
    "obj_loc",
    "view_localization",
}
GEOMETRY_TASKS = {"rotation", "translation", "composition"}
SUPPORTED_TASKS = GEOMETRY_TASKS | SEMANTIC_TASKS


def normalize_query(text: str) -> str:
    text = text.strip().strip(".,:;\"'").replace("_", " ")
    text = re.sub(r"^(?:the|a|an)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()


@dataclass(frozen=True)
class Action:
    kind: str
    direction: str
    value: float


@dataclass(frozen=True)
class SemanticQuery:
    text: str
    role: str
    relation: str = ""


@dataclass(frozen=True)
class TaskSpec:
    task: str
    actions: tuple[Action, ...] = ()
    queries: tuple[SemanticQuery, ...] = ()
    orbit_degrees: float = 0.0
    orbit_direction: str = ""
    requested_distance_m: float | None = None


def parse_instruction(task: str, instruction: str) -> TaskSpec:
    """Parse the MindView instruction templates."""
    task = str(task)
    if task not in SUPPORTED_TASKS:
        raise ValueError(f"Unsupported task: {task!r}")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be non-empty")

    if task in GEOMETRY_TASKS:
        action_pattern = re.compile(
            r"(?P<turnaround>turn\s+around)"
            r"|(?P<turn>turn\s+(?P<turn_dir>left|right)\s+about\s+"
            r"(?P<turn_value>[0-9]+(?:\.[0-9]+)?)\s+degrees?)"
            r"|(?P<move>move\s+(?P<move_dir>forward|backward|left|right)\s+"
            r"about\s+(?P<move_value>[0-9]+(?:\.[0-9]+)?)\s+meters?)",
            flags=re.IGNORECASE,
        )
        actions: list[Action] = []
        for match in action_pattern.finditer(instruction):
            if match.group("turnaround"):
                actions.append(Action("turn", "around", 180.0))
            elif match.group("turn"):
                actions.append(
                    Action(
                        "turn",
                        match.group("turn_dir").lower(),
                        float(match.group("turn_value")),
                    )
                )
            else:
                actions.append(
                    Action(
                        "move",
                        match.group("move_dir").lower(),
                        float(match.group("move_value")),
                    )
                )
        if not actions:
            raise ValueError(f"Could not parse camera action for {task}")
        if task == "rotation" and any(a.kind != "turn" for a in actions):
            raise ValueError("Rotation task unexpectedly contains translation")
        if task == "translation" and any(a.kind != "move" for a in actions):
            raise ValueError("Translation task unexpectedly contains rotation")
        return TaskSpec(task=task, actions=tuple(actions))

    if task == "anchor_guided_relative_repositioning":
        match = re.search(
            r"Move\s+around\s+the\s+(.+?),\s+which.*?about\s+"
            r"([0-9]+(?:\.[0-9]+)?)\s+degrees?\s+to\s+the\s+(left|right)",
            instruction,
            flags=re.IGNORECASE | re.DOTALL,
        )
        opposite = re.search(
            r"Move\s+around\s+the\s+(.+?),\s+which.*?to\s+the\s+opposite\s+side\s+"
            r"of\s+the\s+object\s+from\s+the\s+anchor\s+view",
            instruction,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if match:
            query = normalize_query(match.group(1))
            degrees = float(match.group(2))
            direction = match.group(3).lower()
        elif opposite:
            query = normalize_query(opposite.group(1))
            degrees = 180.0
            direction = "opposite"
        else:
            raise ValueError("Could not parse object-centered orbit instruction")
        return TaskSpec(
            task=task,
            queries=(SemanticQuery(query, "target"),),
            orbit_degrees=degrees,
            orbit_direction=direction,
        )

    if task == "loc-re-facing":
        match = re.search(
            r"Turn\s+to\s+face\s+the\s+(.+?)(?:\.|\n)",
            instruction,
            flags=re.IGNORECASE,
        )
        if not match:
            raise ValueError("Could not parse target-facing instruction")
        phrase = normalize_query(match.group(1))
        # SAM3 is more stable on an atomic category than on a locative clause.
        target = re.split(r"\s+(?:near|next to|beside)\s+", phrase, maxsplit=1)[0]
        return TaskSpec(task=task, queries=(SemanticQuery(normalize_query(target), "target"),))

    if task == "obj_loc":
        block = re.search(
            r"Target object:\s*\n(.+?)(?:\n\n|\Z)",
            instruction,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if not block:
            raise ValueError("Could not parse object-localization statement")
        statement = normalize_query(block.group(1))
        relation_pattern = re.compile(
            r"\s+(to the left of|to the right of|in front of|behind|under|below|"
            r"above|on|near|next to|beside)\s+",
            flags=re.IGNORECASE,
        )
        first = relation_pattern.search(statement)
        target_text = statement if first is None else statement[: first.start()]
        queries: list[SemanticQuery] = [SemanticQuery(normalize_query(target_text), "target")]
        if first is not None:
            matches = list(relation_pattern.finditer(statement))
            for index, rel_match in enumerate(matches):
                start = rel_match.end()
                end = matches[index + 1].start() if index + 1 < len(matches) else len(statement)
                noun = statement[start:end]
                noun = re.sub(r"\s*,?\s*and\s*$", "", noun)
                noun = normalize_query(noun)
                if noun:
                    queries.append(
                        SemanticQuery(noun, "relation", normalize_query(rel_match.group(1)))
                    )
        distance = re.search(
            r"approximately\s+([0-9]+(?:\.[0-9]+)?)\s+meters?",
            instruction,
            flags=re.IGNORECASE,
        )
        return TaskSpec(
            task=task,
            queries=tuple(dict.fromkeys(queries)),
            requested_distance_m=float(distance.group(1)) if distance else None,
        )

    # view_localization: extract atomic objects together with their camera role.
    statement_match = re.search(
        r"Target-camera statement:\s*\n(.+?)(?:\n\n|\Z)",
        instruction,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not statement_match:
        raise ValueError("Could not parse view-localization statement")
    statement = statement_match.group(1).strip().rstrip(".")
    # Express equivalent facing instructions in a common form for parsing.
    statement = re.sub(
        r"^I am (?:looking|oriented) toward the (.+?),",
        r"I face the \1,",
        statement,
        flags=re.IGNORECASE,
    )
    statement = re.sub(
        r"^I am at a position where the (.+?) is behind me and the (.+?) is in front of me$",
        r"I face the \2, with the \1 behind me",
        statement,
        flags=re.IGNORECASE,
    )
    queries = []
    patterns = (
        (
            r"(?:positioned|standing|from\s+a\s+position)\s+near\s+the\s+(.+?)(?:,|\s+and\s+)",
            "location",
            "near",
        ),
        (r"(?:i\s+am\s+|i\s+)?fac(?:e|ing)\s+the\s+(.+?)(?:,|\.|\s+and\s+|$)", "facing", "facing"),
        (r"my\s+view\s+is\s+towards?\s+the\s+(.+?)(?:,|\.|\s+and\s+|$)", "facing", "facing"),
        (r"\bwith\s+the\s+(.+?)\s+to\s+my\s+(left|right)", "camera_side", ""),
        (r"see\s+the\s+(.+?)\s+on\s+the\s+(left|right)(?:\s+side)?", "view_region", ""),
    )
    for pattern, role, relation in patterns:
        for match in re.finditer(pattern, statement, flags=re.IGNORECASE):
            noun = normalize_query(match.group(1))
            rel = relation
            if role in {"view_region", "camera_side"} and match.lastindex and match.lastindex >= 2:
                rel = match.group(2).lower()
            if noun:
                queries.append(SemanticQuery(noun, role, rel))

    near = (
        r"(?:^|\b(?:standing|positioned|while)\s+|\bfrom\s+(?:my|a)\s+position\s+|"
        r"\bi\s+am\s+)near\s+the\s+(.+?)(?=,|\s+facing\b|\s+i\s+(?:am\s+)?fac|\.)"
    )
    for match in re.finditer(near, statement, re.IGNORECASE):
        queries.append(SemanticQuery(normalize_query(match.group(1)), "location", "near"))
    between = re.search(
        r"(?:standing|positioned|centered|located|placed|directly)\s+between\s+the\s+"
        r"(.+?)\s+and\s+the\s+(.+?)(?=,)",
        statement,
        re.IGNORECASE,
    )
    if between and not re.search(r"\bleft and the .+?right\b", statement, re.IGNORECASE):
        queries.extend(
            SemanticQuery(normalize_query(noun), "location", "near") for noun in between.groups()
        )
    if not any(q.role == "facing" for q in queries):
        raise ValueError(f"Could not obtain facing object from statement {statement!r}")
    return TaskSpec(task=task, queries=tuple(dict.fromkeys(queries)))
