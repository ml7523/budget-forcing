"""Parse the frozen train200 ZIP into the dev300 problem schema (CPU only).

Uses only the Python standard library. Never samples questions, executes code
from the archives, generates trajectories, or invents intermediate states.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PROBLEM_KEYS = (
    "uid", "question", "gold", "source", "index", "source_id", "level", "subject",
)
STATE_KEYS = (
    "state_id", "problem_id", "question", "prompt_ids", "prefix_ids", "total_budget",
    "spent_tokens", "model_name", "model_revision", "enable_thinking", "source",
)
PROMPT_SHA = "e4a2d7a99940ae29e7e801f03c455946eac5c77689e745ab0631130aa72ffaa4"
MODEL = "Qwen/Qwen3-14B"
REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_bundle(path, folder):
    with zipfile.ZipFile(path) as archive:
        files = {}
        for info in archive.infolist():
            if info.is_dir():
                continue
            parts = PurePosixPath(info.filename).parts
            if len(parts) == 2 and parts[0] == folder and parts[1] not in (".", ".."):
                require(parts[1] not in files, f"Duplicate ZIP member: {info.filename}")
                files[parts[1]] = archive.read(info)
        return files


def rows(raw):
    result = []
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            require(isinstance(row, dict), f"Line {number}: expected JSON object")
            result.append(row)
    return result


def exact_keys(row, keys):
    require(set(row) == set(keys), f"Unexpected fields: {list(row)}; expected {keys}")


def token_ids(value):
    return isinstance(value, list) and bool(value) and all(type(t) is int and t >= 0 for t in value)


def normalize(text):
    return " ".join(text.split())


def validate_problems(items, count):
    require(len(items) == count, f"Expected {count} problems, got {len(items)}")
    require(len({p["uid"] for p in items}) == count, "Duplicate UIDs")
    require(len({normalize(p["question"]) for p in items}) == count, "Duplicate questions")
    for p in items:
        exact_keys(p, PROBLEM_KEYS)
        require(all(isinstance(p[k], str) and p[k].strip()
                    for k in ("uid", "question", "gold", "subject")), "Empty problem field")
        require(p["source"] == "math_train" and p["source_id"] is None, "Unexpected source")
        require(type(p["index"]) is int and p["index"] >= 0, "Invalid row index")
        require(p["uid"] == f'math_train:{p["subject"]}:{p["index"]}', "UID/index mismatch")
        require(p["level"] in {f"Level {i}" for i in range(1, 6)}, "Invalid level")


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def jsonl_bytes(items):
    return "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in items).encode("utf-8")


def align(reference_path, source_path, output_path, math500_path):
    require(not output_path.exists(), f"Refusing to overwrite existing output: {output_path}")
    reference = read_bundle(reference_path, "dataset_dev300_reference")
    source = read_bundle(source_path, "shared_baseline_train200_v1")
    # Validate the supplied manifests before trusting any archived records.
    source_sums = json.loads(source["SHA256SUMS.json"])
    for name, digest in source_sums.items():
        require(sha(source[name]) == digest, f"Source checksum mismatch: {name}")
    reference_sums = {}
    for line in reference["SHA256SUMS"].decode().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            name = PurePosixPath(name.lstrip("*")).name
            reference_sums[name] = digest
            require(sha(reference[name]) == digest, f"Reference checksum mismatch: {name}")

    ref_problems = rows(reference["problems.jsonl"])
    ref_states = rows(reference["states_dev300_b4096.jsonl"])
    problems = rows(source["problems.jsonl"])
    validate_problems(ref_problems, 300)
    validate_problems(problems, 200)
    require(rows(reference["problems_nogold.jsonl"]) ==
            [{"uid": p["uid"], "question": p["question"]} for p in ref_problems],
            "Reference gold/nogold mismatch")
    ref_by_uid = {p["uid"]: p for p in ref_problems}
    seen_states = set()
    for state in ref_states:
        exact_keys(state, STATE_KEYS)
        require(state["problem_id"] in ref_by_uid, "Unknown reference problem")
        require(state["question"] == ref_by_uid[state["problem_id"]]["question"], "State question mismatch")
        require(token_ids(state["prompt_ids"]) and token_ids(state["prefix_ids"]), "Invalid state tokens")
        p = state["spent_tokens"]
        require(type(p) is int and p in (512, 1024, 2048) and len(state["prefix_ids"]) == p,
                "Invalid reference cut")
        require(state["prefix_ids"][0] == 151667 and 151668 not in state["prefix_ids"], "Invalid thinking prefix")
        require(state["total_budget"] == 4096 and state["model_name"] == MODEL and
                state["model_revision"] == REVISION and state["enable_thinking"] is True,
                "Reference model/budget mismatch")
        digest = sha(json.dumps([state["prompt_ids"], state["prefix_ids"], 4096, p],
                               separators=(",", ":")).encode())
        require(digest == state["state_id"] and digest not in seen_states, "Invalid/duplicate state_id")
        seen_states.add(digest)
    require(len(ref_states) == 657, "Expected 657 reference states")

    # Rebuild the records using the reference field order. Preserve every value.
    aligned = [{k: p[k] for k in PROBLEM_KEYS} for p in problems]
    nogold = [{"uid": p["uid"], "question": p["question"]} for p in aligned]
    require(rows(source["problems_nogold.jsonl"]) == nogold, "Source gold/nogold mismatch")
    prompts = rows(source["prompts_nogold.jsonl"])
    require(len(prompts) == len(aligned), "Prompt count mismatch")
    for p, prompt in zip(aligned, prompts):
        exact_keys(prompt, ("uid", "question", "prompt_ids"))
        require(prompt["uid"] == p["uid"] and prompt["question"] == p["question"], "Prompt order mismatch")
        require(token_ids(prompt["prompt_ids"]), "Invalid prompt token IDs")
    require(source["uids.txt"].decode().splitlines() == [p["uid"] for p in aligned], "UID order mismatch")
    selection = json.loads(source["selection.json"])
    require(selection["selected_uids"] == [p["uid"] for p in aligned], "Selection order mismatch")
    require(sha(source["prompt.txt"]) == PROMPT_SHA, "Prompt template mismatch")
    require(sha((ROOT / "prompt.txt").read_bytes()) == PROMPT_SHA, "Project prompt template mismatch")
    protocol = json.loads(source["protocol.json"])
    require(protocol["model"] == MODEL and protocol["model_revision"] == REVISION and
            protocol["enable_thinking"] is True and protocol["prompt_sha256"] == PROMPT_SHA,
            "Protocol mismatch")
    dist = {"subjects": dict(Counter(p["subject"] for p in aligned)),
            "levels": dict(Counter(p["level"] for p in aligned))}
    require(dist == json.loads(source["distribution.json"]), "Distribution mismatch")
    ref_ids = set(ref_by_uid)
    ref_texts = {normalize(p["question"]) for p in ref_problems}
    require(not ref_ids.intersection(p["uid"] for p in aligned), "UID overlap with dev300")
    require(not ref_texts.intersection(normalize(p["question"]) for p in aligned), "Text overlap with dev300")
    math_raw = math500_path.read_bytes()
    require(sha(math_raw) == "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
            "Local MATH-500 checksum mismatch")
    math_rows = rows(math_raw)
    require(len(math_rows) == 500, "Expected 500 evaluation questions")
    math_texts = {normalize(p["problem"]) for p in math_rows}
    require(not math_texts.intersection(normalize(p["question"]) for p in aligned), "Text overlap with MATH-500")

    report = {
        "status": "passed", "operation": "parse and align existing problems; no resampling or inference",
        "problems": len(aligned), "new_states": 0, "reference_states_validated": len(ref_states),
        "problem_keys": list(PROBLEM_KEYS), "nogold_keys": ["uid", "question"],
        "all_problem_values_and_order_preserved": aligned == problems,
        "source_already_matches_reference_problem_schema": all(tuple(p) == PROBLEM_KEYS for p in problems),
        "source_manifest_files_verified": len(source_sums), "reference_manifest_files_verified": len(reference_sums),
        "source_archive_sha256": sha(source_path.read_bytes()),
        "reference_archive_sha256": sha(reference_path.read_bytes()),
        "overlap_reference_uids": 0, "overlap_reference_normalized_questions": 0,
        "overlap_math500_normalized_questions": 0,
        "prompt_records_validated_and_preserved": len(prompts), "prompt_template_sha256": PROMPT_SHA,
        "selection_seed_from_source": selection["selection_seed"],
        "baseline_seed_from_source": protocol["seed"],
        "not_repeated": {
            "tokenizer_rendering": "Preserved supplied exact prompt_ids; pinned tokenizer not installed locally.",
            "gold_reextraction": "Preserved supplied gold; pinned train source/solutions not provided locally.",
            "history1900_and_pilot3_exclusions": "Source audit preserved as provenance; those datasets not supplied.",
        },
        "states_note": "No gen_ids/trajectories in train200 input. Intermediate states cannot be derived by parsing problems.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Finish validation first, then publish one complete directory.
    with tempfile.TemporaryDirectory(prefix=".align-train200-", dir=output_path.parent) as tmp:
        staging = Path(tmp) / output_path.name
        staging.mkdir()
        (staging / "problems.jsonl").write_bytes(jsonl_bytes(aligned))
        (staging / "problems_nogold.jsonl").write_bytes(jsonl_bytes(nogold))
        (staging / "prompts_nogold.jsonl").write_bytes(jsonl_bytes(prompts))
        for name in ("prompt.txt", "protocol.json", "selection.json", "distribution.json", "uids.txt"):
            (staging / name).write_bytes(source[name])
        provenance = staging / "provenance"
        provenance.mkdir()
        for name, raw in source.items():
            (provenance / name).write_bytes(raw)
        (staging / "alignment_report.json").write_bytes(json_bytes(report))
        (staging / "README.md").write_text(
            "# 固定 200 题：dev300 problems 格式\n\n"
            "已逐行解析，按参考 dev300 的字段及顺序重写；题目、gold、UID、200 题顺序保持原样。"
            "原包的 problems 格式本来就一致，因此标准化后的数据内容没有变化。\n\n"
            "- `problems.jsonl`：8 字段，含 gold，仅评分使用。\n"
            "- `problems_nogold.jsonl`：只有 uid/question，模型输入使用此文件。\n"
            "- `prompts_nogold.jsonl`、`prompt.txt`：保留原包精确 prompt IDs 和模板。\n"
            "- `protocol.json`、`selection.json`、`distribution.json`、`uids.txt`：保留原实验协议与题单。\n"
            "- `alignment_report.json`：本次实际检查及未重新执行的项目。\n"
            "- `provenance/`：原包全部文件，只作来源记录；其中构建脚本依赖原项目，不在本项目执行。\n\n"
            "本包没有轨迹或中途 states。参考包的 657 个 states 来自真实模型生成的 token 前缀，"
            "不能由问题文本直接转换，也不能用空前缀冒充。本次未生成模型轨迹。\n\n"
            "本次已检查所有输入清单哈希、200 题 schema/顺序/唯一性、各文件对齐、"
            "与 dev300/MATH-500 的 UID 或规范化题面重叠，以及 657 个参考 state 的哈希和前缀规则。"
            "tokenizer 重新渲染、源 solution 重新提取 gold、历史 1900/试跑 3 题排除未在本机重跑；"
            "原包审计仅保存在 provenance，不作为本次复核结论。\n\n"
            "复跑（项目根目录；输出目录必须不存在）：\n\n"
            "```bash\npython3 scripts/align_shared_dataset.py \\\n"
            "  --reference /path/to/dataset_dev300_reference.zip \\\n"
            "  --source /path/to/shared_baseline_train200_v1.zip \\\n"
            "  --output data/shared_baseline_train200_v1\n```\n",
            encoding="utf-8",
        )
        sums = {str(p.relative_to(staging)): sha(p.read_bytes())
                for p in sorted(staging.rglob("*")) if p.is_file()}
        (staging / "SHA256SUMS.json").write_bytes(json_bytes(sums))
        staging.rename(output_path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "data/shared_baseline_train200_v1")
    parser.add_argument("--math500", type=Path, default=ROOT / "math500_test.jsonl")
    args = parser.parse_args()
    report = align(args.reference, args.source, args.output, args.math500)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()
