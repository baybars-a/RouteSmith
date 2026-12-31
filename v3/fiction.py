"""Deliberately fictional prompts and outcomes for pipeline integration checks."""

import pandas as pd
from data.xroutebench import dump
from v2.panel import digest
from v3.inputs import MODELS
from v3.prospective import FICTION


def fixture(folder, flip=False):
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, question in enumerate(
        [
            "Name the shade of a lavender flag on the fictional island of Ormolu.",
            "A toy crane holds seven pebbles and drops two. How many remain?",
            "Write a function to invert a list of tiny copper kettles.",
            "Tavi rang the bells after sunrise. When did Tavi ring them?",
            "Which object floats in this imaginary river, a cork or a stone?",
            "Six clocks strike twice apiece. Count all the chimes.",
            "Return a sorted list of the fictional towns in the payload.",
            "At noon Yara folded a map of Port Coral. What did Yara fold?",
            "Pick the edible item, a pear or a porcelain spoon.",
            "How many wings do five two-winged paper gliders have?",
            "Produce a Python expression for the last key in a toy dictionary.",
            "The little fox ran west beyond the dunes. Which way did it run?",
        ]
    ):
        family = ["choice", "math", "programming", "reading"][i % 4]
        for j, model in enumerate(MODELS):
            blank = not j and i in [1, 4, 8]
            rows.append(
                dict(
                    source_split="fictional-demo",
                    embedding_id=i,
                    query=question,
                    task_name="invented-" + family,
                    family=family,
                    model_name=model,
                    performance=float(bool((i + j) % 3 and not blank) != flip),
                    response="  " if blank else "toy",
                    response_time=1.5 + i / 5 + j,
                    input_tokens=50 + i,
                    output_tokens=0 if blank else 20 + 10 * j,
                )
            )
    path = folder / "panel.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    dump(
        folder / "provenance.json",
        dict(
            kind=FICTION,
            authorized=True,
            source="Fictional fixture generator",
            revision="toy-v1",
            collection_method="Handwritten invented examples, no API",
            models=MODELS,
            model_identity="Names stand for test columns only",
            compatible=True,
            rubric_compatibility="Invented binary grades for pipeline testing only",
            sha256=digest(path),
            access=dict(
                custodian="fixture generator",
                previous_access="Fully visible synthetic examples",
                evidence="v3/fiction.py",
                attested_utc="2026-01-01T00:00:00Z",
                unseen_by_policy_designers=False,
                used_for_tuning=False,
            ),
        ),
    )
