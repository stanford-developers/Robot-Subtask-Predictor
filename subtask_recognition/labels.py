"""Explicit instruction aliases applied after decoding each dataset's own IDs."""

INSTRUCTION_ALIASES = {
    "WashLettuce": {
        "turn on the water in the sink": "turn on sink water",
        "turn on the water in the sink and run it over the lettuce": "turn on sink water",
    },
    "KettleBoiling": {
        f"turn on the {location} burner where the kettle is placed":
            "turn on the burner where the kettle is placed"
        for location in ("front-right", "front-left", "center", "left",
                         "rear-left", "rear-right", "front-center")
    },
}


def label_policy(tasks):
    return {"version": 1, "kind": "task-qualified canonical instruction",
            "aliases": {task: dict(INSTRUCTION_ALIASES.get(task, {})) for task in sorted(tasks)}}
