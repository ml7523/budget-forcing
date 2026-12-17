"""Batched BF baseline on the fixed original-question train200 set.

The BF intervention is the one in sllm_exp.methods.budget_forcing: reject at
most max_waits early thinking closes, insert Wait, force a close at the thinking
limit, and use the remaining total budget for the answer. This runner batches
the generation calls so its request latency can be compared with team SC.
Heavy GPU imports are lazy; pure accounting can be tested without vLLM.
"""

from dataclasses import dataclass, field
from importlib.metadata import version
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time


def atomic(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def write_rows(path, rows):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    temporary.replace(path)


def timed_generate(engine, prompts, parameters, clock=time.perf_counter):
    """Match SC's batch-submit to final observed engine-step timing."""
    original = engine.llm_engine.step
    completed = {}
    started = clock()

    def step(*args, **kwargs):
        outputs = original(*args, **kwargs)
        observed = clock()
        for output in outputs:
            if output.finished:
                completed[output.request_id] = observed
        return outputs

    engine.llm_engine.step = step
    try:
        outputs = engine.generate(prompts, parameters)
        wall = clock() - started
    finally:
        engine.llm_engine.step = original
    if any(output.request_id not in completed for output in outputs):
        raise RuntimeError('Cannot observe final vLLM request timing')
    return outputs, wall, started, [completed[output.request_id] for output in outputs]


def account_sample(sample, *, thinking, think_end_id, eos_ids, eos_id, limit):
    """Restore a special stop token hidden by vLLM, charging it once."""
    ids = list(sample.token_ids)
    stop_reason = sample.stop_reason
    hidden_think_end = hidden_eos = 0
    if thinking and (stop_reason == think_end_id or ids[-1:] == [think_end_id]):
        reason = 'think_end'
        if ids[-1:] != [think_end_id]:
            ids.append(think_end_id)
            hidden_think_end = 1
    elif ((ids and ids[-1] in eos_ids) or
          (sample.finish_reason == 'stop' and stop_reason in (None, *eos_ids))):
        reason = 'eos'
        if not ids or ids[-1] not in eos_ids:
            ids.append(eos_id)
            hidden_eos = 1
    elif sample.finish_reason == 'length' and stop_reason is None:
        reason = 'length'
    else:
        raise ValueError(f'Unexpected vLLM finish/stop reason: {sample.finish_reason}/{stop_reason}')
    if len(ids) > limit:
        raise ValueError('Returned and inferred generation exceeds the requested token cap')
    return ids, reason, hidden_think_end, hidden_eos


def score_with_team_v5(scorer, gold, response, question):
    """Use the same extractor, one-sample vote, and grader as team SC."""
    candidate = scorer.extract_math_answer(response) if response is not None else None
    voted = scorer.math_majority_vote([candidate], question=question)
    return {'correct': bool(scorer.math_answers_equivalent(gold, voted, question=question)),
            'has_answer': voted is not None, 'extracted_answer': candidate,
            'voted_answer': voted, 'abstained': voted is None,
            'evaluation_version': scorer.EVALUATION_VERSION}


@dataclass
class BFState:
    position: int
    uid: str
    question: str
    prompt_ids: list[int]
    seed: int
    context: list[int]
    output_ids: list[int] = field(default_factory=list)
    phase: str = 'thinking'
    charged: int = 0
    generated: int = 0
    inserted: int = 0
    thinking_generated: int = 0
    answer_generated: int = 0
    rejected_closes: int = 0
    hidden_think_ends: int = 0
    hidden_eos: int = 0
    waits: int = 0
    input_tokens_submitted: int = 0
    generation_calls: int = 0
    finish_prefix: str = ''
    finish_reason: str = ''
    started_at: float | None = None
    finished_at: float | None = None
    events: list[dict] = field(default_factory=list)


def _force_end(state, think_end_id):
    state.context.append(think_end_id)
    state.output_ids.append(think_end_id)
    state.charged += 1
    state.inserted += 1
    state.events.append({'phase': 'force_end', 'inserted_ids': [think_end_id],
                         'reason': 'think_limit'})
    state.finish_prefix = 'forced_think_end'
    state.phase = 'answer'


def run_batch(engine, tokenizer, public, *, budget, think_limit, max_waits,
              wait_text='Wait', batch_position=0, seed=42, sampling_factory=None,
              clock=time.perf_counter):
    """Return complete BF records and engine-call timings for one batch.

    public contains uid/question/prompt_ids only. Gold is joined after all
    generation finishes. Each active problem submits exactly one request per
    engine call; thinking and answer requests can share a batch.
    """
    if not 1 < think_limit < budget or max_waits < 0 or not public:
        raise ValueError('Invalid BF policy or empty batch')
    if sampling_factory is None:
        from vllm import SamplingParams
        sampling_factory = SamplingParams
    think_start = tokenizer.encode('<think>', add_special_tokens=False)
    think_end = tokenizer.encode('</think>', add_special_tokens=False)
    wait_ids = tokenizer.encode(wait_text, add_special_tokens=False)
    if len(think_start) != 1 or len(think_end) != 1 or not wait_ids:
        raise ValueError('Expected one-token Qwen thinking delimiters and nonempty Wait')
    think_start_id, think_end_id = think_start[0], think_end[0]
    tokenizer_eos = getattr(tokenizer, 'eos_token_ids', None)
    eos_ids = set(tokenizer_eos if isinstance(tokenizer_eos, (list, tuple, set))
                  else [tokenizer_eos])
    eos_ids.add(tokenizer.eos_token_id)
    model_eos = engine.llm_engine.get_model_config().hf_config.eos_token_id
    eos_ids.update(model_eos if isinstance(model_eos, list) else [model_eos])
    eos_ids.discard(None)
    if not eos_ids:
        raise ValueError('Tokenizer has no EOS token')
    eos_id = tokenizer.eos_token_id
    states = [BFState(p.get('problem_position', batch_position+i), p['uid'],
                      p['question'], list(p['prompt_ids']),
                      (seed+p.get('problem_position', batch_position+i)) % 2**32,
                      list(p['prompt_ids']))
              for i, p in enumerate(public)]
    timings = []
    round_number = 0
    while any(state.phase != 'done' for state in states):
        active = []
        prompts = []
        parameters = []
        for state in states:
            if state.phase == 'done':
                continue
            if state.phase == 'thinking' and think_limit - state.charged - 1 < 1:
                _force_end(state, think_end_id)
            limit = (think_limit - state.charged - 1 if state.phase == 'thinking'
                     else budget - state.charged)
            if limit < 1:
                state.phase = 'done'
                state.finish_reason = 'budget_exhausted'
                continue
            active.append(state)
            prompts.append({'prompt_token_ids': list(state.context)})
            parameters.append(sampling_factory(
                n=1, temperature=0.6, top_p=0.95, top_k=20,
                max_tokens=limit, seed=state.seed + (state.waits if state.phase == 'thinking'
                                                     else 1000 + state.waits),
                stop_token_ids=[think_end_id] if state.phase == 'thinking' else None))
        if not active:
            break
        outputs, wall, started, completed = timed_generate(
            engine, prompts, parameters, clock=clock)
        if len(outputs) != len(active):
            raise ValueError('vLLM output count changed')
        timings.append({'batch_first_position': batch_position, 'round': round_number,
                        'uids': [state.uid for state in active], 'engine_wall_seconds': wall})
        round_number += 1
        for state, prompt, params, output, finished in zip(
                active, prompts, parameters, outputs, completed):
            if list(output.prompt_token_ids) != prompt['prompt_token_ids'] or len(output.outputs) != 1:
                raise ValueError('vLLM changed the prompt or sample count')
            if state.started_at is None:
                state.started_at = started
            state.finished_at = finished
            thinking = state.phase == 'thinking'
            ids, reason, hidden_think, hidden_eos = account_sample(
                output.outputs[0], thinking=thinking, think_end_id=think_end_id,
                eos_ids=eos_ids, eos_id=eos_id, limit=params.max_tokens)
            state.generated += len(ids)
            state.charged += len(ids)
            state.hidden_think_ends += hidden_think
            state.hidden_eos += hidden_eos
            state.input_tokens_submitted += len(state.context)
            state.generation_calls += 1
            state.events.append({'phase': state.phase, 'generated_ids': ids,
                                 'reason': reason, 'hidden_think_end': hidden_think,
                                 'hidden_eos': hidden_eos,
                                 'input_tokens_submitted': len(state.context)})
            if thinking:
                state.thinking_generated += len(ids)
                if think_start_id not in state.context and think_start_id not in ids:
                    state.output_ids.extend(ids)
                    state.phase = 'done'
                    state.finish_reason = 'missing_think_start'
                elif reason == 'think_end':
                    if state.waits < max_waits and state.charged + len(wait_ids) + 1 < think_limit:
                        state.context.extend(ids[:-1] + wait_ids)
                        state.output_ids.extend(ids[:-1] + wait_ids)
                        state.charged += len(wait_ids)
                        state.inserted += len(wait_ids)
                        state.rejected_closes += 1
                        state.waits += 1
                        state.events.append({'phase': 'wait', 'inserted_ids': list(wait_ids),
                                             'inserted_text': wait_text,
                                             'reason': 'early_think_end'})
                    else:
                        state.context.extend(ids)
                        state.output_ids.extend(ids)
                        state.finish_prefix = 'natural_think_end'
                        state.phase = 'answer'
                elif reason == 'eos':
                    state.output_ids.extend(ids)
                    state.phase = 'done'
                    state.finish_reason = 'eos_before_answer'
                else:
                    state.context.extend(ids)
                    state.output_ids.extend(ids)
                    _force_end(state, think_end_id)
            else:
                state.answer_generated += len(ids)
                state.output_ids.extend(ids)
                state.phase = 'done'
                state.finish_reason = state.finish_prefix + '/' + reason
            if state.charged != state.generated + state.inserted or state.charged > budget:
                raise ValueError('BF generated/inserted cost exceeds total budget')

    records = []
    for state in states:
        if state.started_at is None or state.finished_at is None:
            raise RuntimeError('BF problem finished without a timed engine request')
        output = tokenizer.decode(state.output_ids, skip_special_tokens=False)
        # Accounted hidden EOS is not part of vLLM's returned token_ids. SC
        # grades only returned token_ids, so omit that synthetic ID for scoring.
        scoring_ids = (state.output_ids[:-1]
                       if state.hidden_eos and state.output_ids[-1:] == [eos_id]
                       else state.output_ids)
        final_channel_present = (think_end_id in state.output_ids and
                                 bool(tokenizer.decode(state.output_ids[
                                     state.output_ids.index(think_end_id)+1:],
                                     skip_special_tokens=True).strip()))
        records.append({'uid': state.uid, 'question': state.question,
                        'problem_position': state.position, 'seed': state.seed,
                        'prompt_ids': state.prompt_ids, 'output_ids': state.output_ids,
                        'raw_response': output,
                        'scorable_response': (tokenizer.decode(scoring_ids, skip_special_tokens=False)
                                              if final_channel_present else None),
                        'final_channel_present': final_channel_present,
                        'charged_tokens': state.charged, 'generated_tokens': state.generated,
                        'inserted_tokens': state.inserted,
                        'thinking_generated_tokens': state.thinking_generated,
                        'answer_generated_tokens': state.answer_generated,
                        'rejected_think_end_tokens': state.rejected_closes,
                        'inferred_unreturned_think_end': state.hidden_think_ends,
                        'inferred_unreturned_eos': state.hidden_eos,
                        'wait_interventions': state.waits,
                        'forced_think_end': state.finish_prefix == 'forced_think_end',
                        'answer_truncated': state.finish_reason.endswith('/length') and
                                            state.finish_prefix in ('natural_think_end', 'forced_think_end'),
                        'truncated': state.finish_reason.endswith('/length') or
                                     state.finish_reason == 'budget_exhausted',
                        'finish_reason': state.finish_reason,
                        'generation_calls': state.generation_calls,
                        'input_tokens_submitted': state.input_tokens_submitted,
                        'request_latency_seconds': state.finished_at - state.started_at,
                        'events': state.events})
    return records, timings


def summarize(rows, timings, config):
    count = len(rows)
    return {'complete': count == 200 and all(row['problem_position'] == i
                                              for i, row in enumerate(rows)),
            'problems': count, 'correct': sum(row['correct'] for row in rows),
            'accuracy': sum(row['correct'] for row in rows)/count if count else None,
            'average_generated_tokens': statistics.mean(row['generated_tokens'] for row in rows) if rows else None,
            'average_charged_tokens': statistics.mean(row['charged_tokens'] for row in rows) if rows else None,
            'average_request_latency_seconds': statistics.mean(row['request_latency_seconds'] for row in rows) if rows else None,
            'median_request_latency_seconds': statistics.median(row['request_latency_seconds'] for row in rows) if rows else None,
            'answer_coverage': statistics.mean(row['has_answer'] for row in rows) if rows else None,
            'truncation_rate': statistics.mean(row['truncated'] for row in rows) if rows else None,
            'answer_truncation_rate': statistics.mean(row['answer_truncated'] for row in rows) if rows else None,
            'forced_think_end_rate': statistics.mean(row['forced_think_end'] for row in rows) if rows else None,
            'average_thinking_generated_tokens': statistics.mean(row['thinking_generated_tokens'] for row in rows) if rows else None,
            'average_answer_generated_tokens': statistics.mean(row['answer_generated_tokens'] for row in rows) if rows else None,
            'average_inserted_tokens': statistics.mean(row['inserted_tokens'] for row in rows) if rows else None,
            'average_wait_interventions': statistics.mean(row['wait_interventions'] for row in rows) if rows else None,
            'total_wait_interventions': sum(row['wait_interventions'] for row in rows),
            'problems_with_wait': sum(row['wait_interventions'] > 0 for row in rows),
            'wait_intervention_distribution': {
                str(n): sum(row['wait_interventions'] == n for row in rows)
                for n in sorted({row['wait_interventions'] for row in rows})},
            'total_recorded_engine_batch_seconds': sum(item['engine_wall_seconds'] for item in timings),
            'total_budget': config['total_budget'], 'think_limit': config['think_limit'],
            'max_waits': config['max_waits'], 'method': 'budget_forcing',
            'evaluation_version': config['evaluation_version']}


def collect(directory, config, dataset_dir, sc_repo, commit=lambda: None):
    from vllm import LLM
    from sllm_exp.data import load_shared_baseline
    from sllm_exp.scoring import load_shared_scorer

    directory = Path(directory)
    dataset = load_shared_baseline(Path(dataset_dir))
    protocol = dataset.protocol
    scorer = load_shared_scorer(Path(sc_repo))
    if (config['model'] != protocol['model'] or config['revision'] != protocol['model_revision'] or
            config['dtype'] != protocol['dtype'] or config['quantization'] != protocol['quantization'] or
            config['total_budget'] not in protocol['budgets'] or config['seed'] != protocol['seed'] or
            config['sampling'] != {name: protocol[name] for name in ('temperature', 'top_p', 'top_k')} or
            protocol['enable_thinking'] is not True or
            config['dataset_file_hashes'] != dataset.file_hashes or
            config['evaluation_version'] != scorer.EVALUATION_VERSION):
        raise ValueError('BF run differs from the fixed team protocol')
    if not 1 < config['think_limit'] < config['total_budget'] or config['max_waits'] < 0:
        raise ValueError('Invalid BF thinking policy')
    directory.mkdir(parents=True, exist_ok=True)
    record_dir = directory / 'records'
    record_dir.mkdir(exist_ok=True)
    manifest = {**config,
                'packages': {name: version(name) for name in
                             ('vllm', 'torch', 'transformers', 'math-verify')},
                'problem_ids': [row['unique_id'] for row in dataset.rows],
                'dataset_split': 'train',
                'seed_rule': '(42 + problem position) % 2**32; BF continuation uses +waits, answer uses +1000+waits',
                'cost_policy': 'all generated tokens, inferred hidden stops, rejected closes and inserted controls; prompt excluded',
                'latency_definition': 'first batch submission to final observed engine-step output per problem; all BF phases and batch enqueue included',
                'batch_time_definition': 'wall time for every engine.generate call; excludes model load and grading'}
    manifest_path = directory / 'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('Configuration, source or environment changed; refusing resume')
    atomic(manifest_path, manifest)
    atomic(directory / 'runtime.json', {'python': sys.version,
           'nvidia_smi': subprocess.check_output(['nvidia-smi'], text=True),
           'pip_freeze': subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)})
    for name in (*dataset.file_hashes, 'SHA256SUMS.json'):
        (directory / name).write_bytes((Path(dataset_dir) / name).read_bytes())
    engine = None
    rows = []
    timing_path = directory / 'batch_timings.json'
    timings = json.loads(timing_path.read_text()) if timing_path.exists() else []
    selected = dataset.rows[:config['num_problems']]
    for begin in range(0, len(selected), config['batch_size']):
        group = selected[begin:begin+config['batch_size']]
        pending = [(i, row) for i, row in enumerate(group, begin)
                   if not (record_dir / f'{i:05d}.json').exists()]
        if pending:
            if engine is None:
                engine = LLM(model=config['model'], revision=config['revision'],
                    tokenizer_revision=config['revision'], dtype='bfloat16',
                    quantization=None, tensor_parallel_size=1, max_model_len=16384,
                    max_num_seqs=config['batch_size'], gpu_memory_utilization=0.90,
                    enable_prefix_caching=True, seed=config['seed'], enforce_eager=True)
            tokenizer = engine.get_tokenizer()
            public = []
            template = (Path(dataset_dir) / 'prompt.txt').read_text()
            for i, row in pending:
                user_prompt = template.format(question=row['problem']).strip()
                chat = tokenizer.apply_chat_template(
                    [{'role': 'user', 'content': user_prompt}], tokenize=False,
                    add_generation_prompt=True, enable_thinking=True)
                rendered = list(tokenizer(chat, add_special_tokens=False)['input_ids'])
                if rendered != row['prompt_ids'] or len(rendered) + config['total_budget'] > 16384:
                    raise ValueError(f'Prompt IDs or context limit differ for {row["unique_id"]}')
                public.append({'uid': row['unique_id'], 'question': row['problem'],
                               'problem_position': i, 'prompt_ids': rendered})
            batch_rows, batch_timings = run_batch(
                engine, tokenizer, public, budget=config['total_budget'],
                think_limit=config['think_limit'], max_waits=config['max_waits'],
                wait_text=config['wait_text'], batch_position=begin,
                seed=config['seed'])
            for (i, problem), row in zip(pending, batch_rows):
                if row['uid'] != problem['unique_id'] or row['problem_position'] != i:
                    raise ValueError('BF problem position changed')
                # Gold enters only after every generation call for this batch.
                score = score_with_team_v5(scorer, problem['answer'],
                                           row.pop('scorable_response'),
                                           question=problem['problem'])
                row.update(gold=problem['answer'], **score)
                atomic(record_dir / f'{i:05d}.json', row)
            timings.extend(batch_timings)
            atomic(timing_path, timings)
            commit()
        for i, problem in enumerate(group, begin):
            row = json.loads((record_dir / f'{i:05d}.json').read_text())
            if row['uid'] != problem['unique_id'] or row['problem_position'] != i:
                raise ValueError('BF checkpoint question changed')
            rows.append(row)
        write_rows(directory / 'results.jsonl', rows)
        atomic(directory / 'progress.json', {'completed': len(rows), 'requested': len(selected)})
        commit()
        print(f'[BF] {len(rows)}/{len(selected)} | correct={sum(row["correct"] for row in rows)}', flush=True)
    summary = summarize(rows, timings, config)
    atomic(directory / 'summary.json', summary)
    with (directory / 'results.csv').open('w', newline='') as handle:
        fields = ['uid', 'correct', 'voted_answer', 'charged_tokens',
                  'generated_tokens', 'request_latency_seconds', 'seed',
                  'thinking_generated_tokens', 'answer_generated_tokens',
                  'inserted_tokens', 'rejected_think_end_tokens',
                  'forced_think_end', 'wait_interventions', 'truncated',
                  'answer_truncated']
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    atomic(directory / 'SHA256SUMS.json', {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
           for p in directory.iterdir() if p.is_file() and p.name != 'SHA256SUMS.json'
           and not p.name.endswith('.lock')})
    commit()
    return summary
