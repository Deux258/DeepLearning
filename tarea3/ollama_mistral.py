"""Generación reproducible de Mistral 7B con el servidor local de Ollama."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from comun import MAX_EVAL_TOKENS, ROOT, load_prompts
from revision import guardar_csv, leer_csv


MODEL = "mistral:7b-instruct"
CONFIGS = ("mistral_zero_shot", "mistral_few_shot")
PROTOCOL = "ollama_roles_num_predict_v1"
URL = "http://127.0.0.1:11434"
OPTIONS = {"temperature": 0, "num_predict": MAX_EVAL_TOKENS, "seed": 42}


def demostraciones(prompts):
    return [turn for demo in prompts["few_shot"] for turn in (
        {"role": "user", "content": demo["prompt"]},
        {"role": "assistant", "content": demo["respuesta"]},
    )]


def firma(revision, config, cases, context):
    return sha256(json.dumps([PROTOCOL, revision, config, OPTIONS, cases, context],
                             sort_keys=True).encode("utf-8")).hexdigest()


def ollama(path, payload=None):
    request = Request(URL + path, None if payload is None else json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=300) as response:
            return json.load(response)
    except URLError as error:
        raise RuntimeError(f"Ollama local ({path}): {error}") from error


def generar(split, folder):
    prompts = load_prompts()
    cases = prompts[split]
    demos = demostraciones(prompts)
    model = next((item for item in ollama("/api/tags")["models"] if item["name"] == MODEL), None)
    if not model:
        raise RuntimeError(f"Descarga el modelo con ollama pull {MODEL}.")
    revision = f"{MODEL}@{model['digest']}"
    model_version = ollama("/api/version")["version"]
    folder.mkdir(parents=True, exist_ok=True)
    for config, context in zip(CONFIGS, ([], demos), strict=True):
        signature = firma(revision, config, cases, context)
        file = folder / f"{config}.csv"
        checkpoint = file.with_suffix(".partial.csv")
        source = file if file.exists() else checkpoint
        rows = leer_csv(source) if source.exists() else []
        if (any(row.get("firma") != signature for row in rows)
                or [row["prompt_id"] for row in rows] != [case["prompt_id"] for case in cases[:len(rows)]]
                or file.exists() and len(rows) != len(cases)):
            raise ValueError(f"{source.name}: la generación guardada pertenece a otro protocolo o conjunto.")
        for case in cases[len(rows):]:
            result = ollama("/api/chat", {
                "model": MODEL, "messages": [*context, {"role": "user", "content": case["prompt"]}],
                "stream": False, "options": OPTIONS,
            })
            count = result["eval_count"]
            if not result["done"] or not 0 < count <= MAX_EVAL_TOKENS:
                raise ValueError(f"{config}/{case['prompt_id']}: Ollama devolvió {count} tokens.")
            answer = result["message"]["content"].strip()
            rows.append({
                "prompt_id": case["prompt_id"], "configuracion": config, "respuesta": answer,
                "tokens_generados": count, "vacia": not answer,
                "limite_tokens": result.get("done_reason") == "length" or count == MAX_EVAL_TOKENS,
                "max_new_tokens": MAX_EVAL_TOKENS, "revision": revision, "adaptador": "",
                "protocolo": PROTOCOL, "firma": signature, "version_ollama": model_version,
            })
            guardar_csv(checkpoint, rows)
            print(f"{config} · {len(rows)}/{len(cases)} · {count} tokens", flush=True)
        if not file.exists():
            checkpoint.replace(file)
        print(f"{file.name} · {len(rows)} respuestas guardadas", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("piloto", "final"))
    parser.add_argument("--salida", type=Path)
    args = parser.parse_args()
    generar(args.split, args.salida or ROOT / ".runtime" / "mistral" / args.split)
