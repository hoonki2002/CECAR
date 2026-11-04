import inspect
import json
import os
import random
import warnings

from tqdm import tqdm
from typing import List

import numpy as np
import torch

from bigcode_eval import tasks
from bigcode_eval.generation import parallel_generations

_WARNING = """
################################################################################
                                  !!!WARNING!!!
################################################################################
The "code_eval"/"apps_metric" you are about to use, execute untrusted 
model-generated code in Python.
Although it is highly unlikely that model-generated code will do something
overtly malicious in response to this test suite, model-generated code may act
destructively due to a lack of model capability or alignment.
Users are strongly encouraged to sandbox this evaluation suite so that it
does not perform destructive actions on their host or network. For more
information on how OpenAI sandboxes its code, see the paper "Evaluating Large
Language Models Trained on Code" (https://arxiv.org/abs/2107.03374).
Once you have read this disclaimer and taken appropriate precautions, set the argument 
"allow_code_execution" to True.
################################################################################\
"""

class Evaluator:
    def __init__(self, accelerator, model, tokenizer, args):
        self.accelerator = accelerator
        self.model = model
        self.tokenizer = tokenizer
        self.args = args

        # setup arguments
        self.metric_output_path = args.metric_output_path

        # code evaluation permission
        self.allow_code_execution = args.allow_code_execution

    def generate_text(self, task_name, intermediate_generations=None):
        task = tasks.get_task(task_name, self.args)
        dataset = task.get_dataset()
        # if args.limit is None, use all samples
        # if args.limit is used, make sure args.limit_start + args.limit <= len(dataset)
        n_tasks = min(self.args.limit, len(dataset) - self.args.limit_start) if self.args.limit else len(dataset)
        # when args.limit is None
        # adjust n_tasks by args.limit_start to prevent out of bounds issues 
        if not self.args.limit:
            n_tasks -= self.args.limit_start
        references = [task.get_reference(dataset[i]) for i in range(self.args.limit_start, self.args.limit_start+n_tasks)]

        if self.args.check_references:
            if "get_solution" in inspect.signature(task.get_reference).parameters:
                solutions = [[task.get_reference(dataset[i], get_solution=True)] for i in range(self.args.limit_start, self.args.limit_start+n_tasks)]
            else:
                solutions = [[ref] for ref in references]
            return solutions, references

        curr_generations = []  # list[list[str | None] | None]
        if intermediate_generations:
            curr_generations = [gen for gen in intermediate_generations if gen]
            n_tasks -= len(curr_generations)
        intermediate_save_generations_path = f"{os.path.splitext(self.args.save_generations_path)[0]}_{task_name}_intermediate.json"
        curr_sample_idx = len(curr_generations)

        # Simulation model: batched generation (multiple questions at once)
        if getattr(self.args, "simulation_model", None) is not None:
            generations = self._generate_with_simulation(task, dataset, n_tasks)
        else:
            generations = parallel_generations(
                task,
                dataset,
                self.accelerator,
                self.model,
                self.tokenizer,
                n_tasks=n_tasks,
                args=self.args,
                curr_sample_idx=curr_sample_idx,  # curr_sample_idx will added to limit_start to fix indexing
                save_every_k_tasks=self.args.save_every_k_tasks,
                intermediate_generations=curr_generations,
                intermediate_save_generations_path=intermediate_save_generations_path,
            )

        if len(generations[0]) > self.args.n_samples:
            generations = [l[: self.args.n_samples] for l in generations]
            warnings.warn(
                f"Number of tasks wasn't proportional to number of devices, we removed extra predictions to only keep nsamples={self.args.n_samples}"
            )
        return generations, references

    def evaluate(self, task_name, intermediate_generations=None):
        task = tasks.get_task(task_name, self.args)
        if task.requires_execution and not self.allow_code_execution:
            raise ValueError(_WARNING)

        generations, references = self.generate_text(task_name, intermediate_generations=intermediate_generations)

        if self.accelerator.is_main_process:
            if not self.args.load_generations_path:
                save_generations_path = f"{os.path.splitext(self.args.save_generations_path)[0]}_{task_name}.json"
                self.save_json_files(generations, references, save_generations_path, f"references_{task_name}.json")

            # make sure tokenizer plays nice with multiprocessing
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            if self.allow_code_execution and task.requires_execution:
                os.environ["HF_ALLOW_CODE_EVAL"] = "1"
            print("Evaluating generations...")
            results = task.process_results(generations, references)
            return results

    def _generate_with_simulation(self, task, dataset, n_tasks):
        """Batched generation for the simulation models - processes multiple questions at once"""
        generations = []

        # Decoding settings: sampling (e.g. temperature 0.7, top-p 0.95) or greedy (do_sample False / temperature 0)
        do_sample = bool(getattr(self.args, "do_sample", False))
        temperature = float(getattr(self.args, "temperature", 1.0))
        top_p = float(getattr(self.args, "top_p", 1.0))
        top_k = int(getattr(self.args, "top_k", 0))
        seed = int(getattr(self.args, "seed", 0))
        print(f"[generate] do_sample={do_sample} temperature={temperature} top_p={top_p} top_k={top_k} seed={seed}")

        question_batch_size = getattr(self.args, 'question_batch_size', 1)

        # Intermediate save path
        save_path = f"{os.path.splitext(self.args.save_generations_path)[0]}_simulation_intermediate.json"

        # Process questions in batches
        total_batches = (n_tasks + question_batch_size - 1) // question_batch_size

        # ---- resume: continue from the last completed problem if an identical run was interrupted ----
        resume_path = save_path.replace("_simulation_intermediate.json", "_simulation_resume.json")
        signature = {
            "version": 1,
            "simulation_model": getattr(self.args, "simulation_model", None),
            "tasks": getattr(self.args, "tasks", None),
            "cache_policy": getattr(self.args, "cache_policy", None),
            "mode": getattr(self.args, "mode", None),
            "bonus_strategy": getattr(self.args, "bonus_strategy", None),
            "cache_size": getattr(self.args, "cache_size", None),
            "topk_threshold": getattr(self.args, "topk_threshold", None),
            "lambda_cache": getattr(self.args, "lambda_cache", None),
            "top_J": getattr(self.args, "top_J", None),
            "do_sample": do_sample, "temperature": temperature, "top_p": top_p, "top_k": top_k, "seed": seed,
            "limit_start": getattr(self.args, "limit_start", 0), "limit": getattr(self.args, "limit", None),
            "n_tasks": n_tasks, "max_length_generation": getattr(self.args, "max_length_generation", None),
            "use_chat_template": bool(getattr(self.args, "use_chat_template", False)),
            "question_batch_size": question_batch_size,
        }
        start_batch = 0
        if bool(getattr(self.args, "resume", True)) and os.path.exists(save_path) and os.path.exists(resume_path):
            try:
                with open(resume_path) as fp:
                    meta = json.load(fp)
                with open(save_path) as fp:
                    saved = json.load(fp)
            except Exception as e:  # unreadable -> start over
                meta, saved = None, None
                print(f"[resume] could not read the saved state ({e}); starting from the first problem")
            if meta is not None and meta.get("signature") == signature:
                n_done = min(int(meta.get("n_done", 0)), len(saved), n_tasks)
                n_done -= n_done % question_batch_size
                if n_done > 0 and meta.get("sim_state") is not None and hasattr(self.model, "load_resume_state"):
                    generations = saved[:n_done]
                    self.model.load_resume_state(meta["sim_state"])
                    start_batch = n_done // question_batch_size
                    print(f"[resume] continuing from problem {n_done + 1}/{n_tasks} (first {n_done} generations and cache statistics restored)")
            elif meta is not None:
                stamp = __import__("time").strftime("%Y%m%d_%H%M%S")
                os.replace(save_path, f"{save_path}.stale_{stamp}")
                os.replace(resume_path, f"{resume_path}.stale_{stamp}")
                print("[resume] saved state was produced with different settings; moved aside and starting from the first problem")
        elif os.path.exists(resume_path):
            os.remove(resume_path)

        def _dump_atomic(path, obj):
            tmp = path + ".tmp"
            with open(tmp, "w") as fp:
                json.dump(obj, fp)
            os.replace(tmp, path)

        for batch_idx in tqdm(range(start_batch, total_batches), desc="Generating (batched)",
                              total=total_batches, initial=start_batch):
            batch_start = batch_idx * question_batch_size
            batch_end = min(batch_start + question_batch_size, n_tasks)
            actual_batch_size = batch_end - batch_start

            batch_indices = list(range(
                self.args.limit_start + batch_start,
                self.args.limit_start + batch_end
            ))

            # per-problem seed: a resumed run then reproduces exactly what an uninterrupted run would generate
            batch_seed = (seed * 1000003 + batch_indices[0]) % (2 ** 31 - 1)
            random.seed(batch_seed)
            np.random.seed(batch_seed)
            torch.manual_seed(batch_seed)
            torch.cuda.manual_seed_all(batch_seed)

            try:
                # Collect prompts for this batch
                prompts = [task.get_prompt(dataset[i]) for i in batch_indices]
                original_prompts = prompts.copy()

                # Apply chat template if enabled
                if getattr(self.args, "use_chat_template", False):
                    processed_prompts = []
                    for prompt in prompts:
                        messages = [{"role": "user", "content": prompt}]
                        processed = self.tokenizer.apply_chat_template(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=getattr(self.args, "enable_thinking", False)
                        )
                        processed_prompts.append(processed)
                    prompts = processed_prompts

                # Tokenize with padding (left padding for generation)
                self.tokenizer.padding_side = "left"
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token

                inputs = self.tokenizer(
                    prompts,
                    padding=True,
                    return_tensors="pt",
                    truncation=True,
                    max_length=getattr(self.args, "max_seq_len", 4096)
                )

                input_ids = inputs.input_ids.to("cuda")
                attention_mask = inputs.attention_mask.to("cuda")

                # Generate with the requested decoding settings
                with torch.no_grad():
                    output_ids = self.model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=self.args.max_length_generation,
                        do_sample=do_sample,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                    )

                # Process each result in the batch
                for b in range(actual_batch_size):
                    # Decode generated text (skip special tokens to remove pad/eos/bos)
                    generated_text = self.tokenizer.decode(
                        output_ids[b],
                        skip_special_tokens=True
                    )

                    # Remove prompt from generated text
                    prompt = prompts[b]
                    original_prompt = original_prompts[b]

                    # Also decode prompt without special tokens for comparison
                    prompt_clean = self.tokenizer.decode(
                        self.tokenizer.encode(prompt, add_special_tokens=False),
                        skip_special_tokens=True
                    )

                    if generated_text.startswith(prompt_clean):
                        generated_code = generated_text[len(prompt_clean):]
                    elif generated_text.startswith(prompt):
                        generated_code = generated_text[len(prompt):]
                    else:
                        # Fallback: just use the generated text
                        generated_code = generated_text

                    # Stop word processing
                    if task.stop_words:
                        for stop_word in task.stop_words:
                            if stop_word in generated_code:
                                generated_code = generated_code[:generated_code.index(stop_word)]

                    # Prepend original prompt for proper evaluation
                    final_text = original_prompt + generated_code

                    # n_samples=1 (greedy decoding)
                    generations.append([final_text])

                # Clear routing record to free memory (don't save it)
                if hasattr(self.model, 'routing_record'):
                    self.model.routing_record = []

                # Reset cache state for next batch (this also folds the problem's cache statistics into the totals)
                self.model.remove_experts()
                torch.cuda.empty_cache()

                # Save intermediate results, then the resume state (generations first: after a crash in between,
                # the resume state is one problem behind and that problem is simply generated again)
                _dump_atomic(save_path, generations)
                _dump_atomic(resume_path, {
                    "signature": signature,
                    "n_done": len(generations),
                    "sim_state": self.model.get_resume_state() if hasattr(self.model, "get_resume_state") else None,
                })

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"\nOOM at batch {batch_idx}. Saving {len(generations)} generations to {save_path}")
                    with open(save_path, "w") as fp:
                        json.dump(generations, fp)
                    torch.cuda.empty_cache()
                raise e

        print(f"Intermediate generations saved to: {save_path}")
        return generations

    def save_json_files(
        self,
        generations: List[str],
        references: List[str],
        save_generations_path: str,
        save_references_path: str,
    ) -> None:
        if self.args.save_generations:
            with open(save_generations_path, "w") as fp:
                json.dump(generations, fp)
                print(f"generations were saved at {save_generations_path}")
        if self.args.save_references:
            with open(save_references_path, "w") as fp:
                json.dump(references, fp)
                print(f"references were saved at {save_references_path}")
