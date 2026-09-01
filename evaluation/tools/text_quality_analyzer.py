# Copyright 2024 THU-BPM MarkLLM.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# =======================================================
# text_quality_analyzer.py
# Description: Analyze text quality using various metrics
# =======================================================

import math
import os
import torch
import sacrebleu

# BERTScore is only needed by BERTScoreCalculator. It pulls in pandas, which can be
# unavailable (e.g. blocked compiled extension), so keep the module importable for the
# code-benchmark judgers and fail only when BERTScoreCalculator is actually constructed.
try:
    from bert_score import BERTScorer
except ImportError as _bert_score_import_error:  # pragma: no cover
    BERTScorer = None
    _BERT_SCORE_UNAVAILABLE = _bert_score_import_error
else:
    _BERT_SCORE_UNAVAILABLE = None

from rouge_score import rouge_scorer
from utils.openai_utils import OpenAIAPI
from exceptions.exceptions import CodeExecutionError, InvalidAnswerError


class TextQualityAnalyzer:
    """Base class for text quality analyzer."""

    def __init__(self) -> None:
        pass

    def analyze(self, text: str):
        pass


class DirectTextQualityAnalyzer(TextQualityAnalyzer):
    """Base class for direct text quality analyzer."""

    def __init__(self) -> None:
        pass

    def analyze(self, text: str):
        pass


class ReferencedTextQualityAnalyzer(TextQualityAnalyzer):
    """Base class for referenced text quality analyzer."""

    def __init__(self) -> None:
        pass

    def analyze(self, text: str, reference):
        pass


class ExternalDiscriminatorTextQualityAnalyzer(TextQualityAnalyzer):
    """Base class for external discriminator text quality analyzer."""

    def __init__(self) -> None:
        pass

    def analyze(self, text1: str, text2: str, description: str):
        pass


class PPLCalculator(DirectTextQualityAnalyzer):
    """Perplexity calculator for text quality analysis."""

    def __init__(self, model, tokenizer, device='cuda') -> None:
        """
            Initialize the perplexity calculator.

            Parameters:
                model: The language model for perplexity calculation.
                tokenizer: The tokenizer for the language model.
                device (str): The device to use for the calculation.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    def analyze(self, text: str):
        """Calculate the perplexity of the given text."""
        criterion = torch.nn.CrossEntropyLoss()
        encoded_text = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(self.device)
        logits = self.model(torch.unsqueeze(encoded_text, 0), return_dict=True).logits[0]
        loss = criterion(logits[:-1], encoded_text[1:])
        ppl = torch.exp(loss)
        return ppl.item()


class LogDiversityAnalyzer(DirectTextQualityAnalyzer):
    """Log diversity analyzer for text quality analysis."""
    
    def __init__(self) -> None:
        super().__init__()

    def _eval_text(self, text: str, ngram: int):
        """Evaluate text to compute the number of unique and total n-grams."""
        tokens = text.split()
        ngram_set = set()
        total_ngrams = 0

        for i in range(len(tokens) - ngram + 1):
            ngram_set.add(" ".join(tokens[i:i + ngram]))
            total_ngrams += 1

        return len(ngram_set), total_ngrams

    def _eval_one_instance(self, text: str, ngram_list: list):
        """Evaluate a single text instance for multiple n-gram lengths."""
        results = {}
        for n in ngram_list:
            unique, total = self._eval_text(text, n)
            results[n] = {"unique": unique, "total": total}
        unique_tokens = set(text.split())
        return results, unique_tokens

    def analyze(self, text: str):
        """Analyze text to compute log diversity based on n-gram uniqueness."""
        ngram_list = [2, 3, 4]
        prediction_results = {n: {"unique": 0, "total": 0} for n in ngram_list}
        unique_token_set = set()

        stripped_text = text.strip()
        ngram_results, unique_tokens = self._eval_one_instance(stripped_text, ngram_list)

        unique_token_set.update(unique_tokens)

        for n in ngram_list:
            prediction_results[n]["unique"] += ngram_results[n]["unique"]
            prediction_results[n]["total"] += ngram_results[n]["total"]

        # Compute diversity scores for each n-gram length
        diversity_scores = [
            1 - (prediction_results[n]["unique"] / prediction_results[n]["total"])
            for n in ngram_list
        ]

        # Overall diversity is the product of individual n-gram diversities
        overall_diversity = (1 - diversity_scores[0] / 100) * (1 - diversity_scores[1] / 100) * (1 - diversity_scores[2] / 100)
        log_diversity = -math.log(max(1 - overall_diversity, math.exp(-20)))

        return log_diversity


class BLEUCalculator(ReferencedTextQualityAnalyzer):
    """BLEU calculator for text quality analysis."""

    def __init__(self) -> None:
        pass

    def analyze(self, text: str, reference: str):
        """Calculate the BLEU score of the given text with the reference."""
        b = sacrebleu.corpus_bleu([text], [[reference]]).score
        return b


class ROUGE1Calculator(ReferencedTextQualityAnalyzer):
    """ROUGE1 calculator for text quality analysis."""

    def __init__(self) -> None:
        pass

    def analyze(self, text: str, reference: str):
        """Calculate the ROUGE-1 score of the given text with the reference."""
        scorer = rouge_scorer.RougeScorer(['rouge1'], use_stemmer=True)
        scores = scorer.score(text, reference)
        return scores['rouge1'].fmeasure


class ROUGE2Calculator(ReferencedTextQualityAnalyzer):
    """ROUGE2 calculator for text quality analysis."""

    def __init__(self) -> None:
        pass

    def analyze(self, text: str, reference: str):
        """Calculate the ROUGE-2 score of the given text with the reference."""
        scorer = rouge_scorer.RougeScorer(['rouge2'], use_stemmer=True)
        scores = scorer.score(text, reference)
        return scores['rouge2'].fmeasure


class ROUGELCalculator(ReferencedTextQualityAnalyzer):
    """ROUGEL calculator for text quality analysis."""

    def __init__(self) -> None:
        pass

    def analyze(self, text: str, reference: str):
        """Calculate the ROUGE-L score of the given text with the reference."""
        scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        scores = scorer.score(text, reference)
        return scores['rougeL'].fmeasure
    

class BERTScoreCalculator(ReferencedTextQualityAnalyzer):
    """BERTScore calculator for text quality analysis."""

    def __init__(self, model_path: str) -> None:
        if BERTScorer is None:
            raise ImportError(
                "BERTScoreCalculator requires the 'bert_score' package (and its pandas "
                "dependency), which failed to import."
            ) from _BERT_SCORE_UNAVAILABLE
        self.model_path = model_path
        self.bert_scorer = BERTScorer(
            model_type=model_path,
            num_layers=8,
            batch_size=32,
            nthreads=4,
            all_layers=False,
            idf=False,
            device='cuda' if torch.cuda.is_available() else 'cpu',
            rescale_with_baseline=False,
            lang="en"
        )
    
    def analyze(self, text: str, reference: str):
        """Calculate the BERTScore of the given text with the reference."""
        P, R, F1 = self.bert_scorer.score([text], [reference])
        return F1.tolist()[0]


class PassOrNotJudger(ReferencedTextQualityAnalyzer):
    """
    Pass/fail judger for code benchmarks.

    Dispatches on reference['eval_mode']:
      humaneval_check  — prompt + completion + test + check(entry_point)
      mbpp_asserts     — prompt + completion + assert lines (no check())
      humanevalpack    — prompt + completion + test; skip appended check if already present
      ds1000_harness   — use DS1000Judger (HKUNLP problem.test)
    """

    def __init__(self) -> None:
        pass

    def _check_humaneval(self, prompt: str, completion: str, test: str, entry_point: str) -> int:
        check_program = (
            prompt + "\n" + completion + "\n" + test + "\n" + f"check({entry_point})"
        )
        try:
            exec_globals = {}
            exec(check_program, exec_globals)
            return 1
        except BaseException:
            return 0

    def _check_mbpp_asserts(self, prompt: str, completion: str, test: str) -> int:
        # code-watermark / HF code_eval: reference is assert lines only.
        # Completions are typically full programs; try completion+asserts, then prompt+completion+asserts.
        candidates = [
            completion + "\n" + test,
            prompt + "\n" + completion + "\n" + test,
        ]
        for program in candidates:
            try:
                exec_globals = {}
                exec(program, exec_globals)
                return 1
            except BaseException:
                continue
        return 0

    def _check_humanevalpack(
        self, prompt: str, completion: str, test: str, entry_point: str
    ) -> int:
        # Pack tests often already include check(...); avoid double-append.
        if "check(" in test:
            check_program = prompt + "\n" + completion + "\n" + test
        else:
            check_program = (
                prompt + "\n" + completion + "\n" + test + "\n" + f"check({entry_point})"
            )
        try:
            exec_globals = {}
            exec(check_program, exec_globals)
            return 1
        except BaseException:
            return 0

    def _check_correctness(self, prompt: str, completion: str, test: str, entry_point: str):
        """Backward-compatible HumanEval-style check."""
        return self._check_humaneval(prompt, completion, test, entry_point)

    def analyze(self, text: str, reference: dict):
        """Check if the text passes the correctness test."""
        mode = reference.get("eval_mode", "humaneval_check")
        task = reference["task"]
        test = reference["test"]
        entry_point = reference.get("entry_point", "solution")

        if mode == "humaneval_check":
            return self._check_humaneval(task, text, test, entry_point)
        if mode == "mbpp_asserts":
            return self._check_mbpp_asserts(task, text, test)
        if mode == "humanevalpack":
            return self._check_humanevalpack(task, text, test, entry_point)
        if mode == "ds1000_harness":
            raise NotImplementedError(
                "DS-1000 grading uses the official problem.test(generation) harness "
                "(see code-watermark/lm_eval/tasks/ds1000.py). "
                "Wire DS1000Judger before using PassOrNotJudger on ds1000_harness refs."
            )
        raise ValueError(f"Unknown eval_mode: {mode!r}")


class DS1000Judger(ReferencedTextQualityAnalyzer):
    """Grade a DS-1000 completion via HKUNLP ``problem.test(completion)``.

    The official harness inserts *only* the generated snippet at ``[insert]`` in
    ``code_context.txt``; it does not take the full natural-language prompt.
    """

    def __init__(self, problem_by_reference=None) -> None:
        self.problem_by_reference = problem_by_reference or {}

    def analyze(self, text: str, reference: dict):
        ref_code = reference.get("reference_code")
        problem = self.problem_by_reference.get(ref_code)
        if problem is None:
            raise KeyError(
                f"No DS-1000 problem for reference_code={ref_code!r} "
                f"(task_id={reference.get('task_id')}, library={reference.get('library')})."
            )
        completion = (text or "").strip()
        cwd = os.getcwd()
        try:
            try:
                return 1 if problem.test(completion) else 0
            except BaseException:
                return 0
        finally:
            try:
                os.chdir(cwd)
            except OSError:
                pass

class GPTTextDiscriminator(ExternalDiscriminatorTextQualityAnalyzer):
    """GPT text discriminator for text quality analysis."""

    def __init__(self, openai_model: str, task_description: str) -> None:
        """
            Initialize the GPT text discriminator.

            Parameters:
                openai_model (str): The OpenAI model to use for text discrimination.
                task_description (str): The description of the task for text discrimination.
        """
        self.openai_model = openai_model
        self.task_description = task_description
    
    def _get_query(self, text1: str, text2: str, question: str):
        """Get the query for text discrimination."""

        query = f"Task Description: {self.task_description}\n"
        query += f"Question: {question}\n"
        query += f"Answer 1: {text1}\n"
        query += f"Answer 2: {text2}\n"
        query += f"Which anwser is better? Only return a number."
        query += f"Return 1 if the first text is better, 2 if the second text is better, 0 if they are equal."
        return query

    def analyze(self, text1: str, text2: str, question: str):
        """Analyze the text to determine which one is better."""
        openai_util = OpenAIAPI(model=self.openai_model, temperature=0.2, 
                                system_content="You are a helpful assistant to determine which of the two answers is better based on the given task description.")
        query = self._get_query(text1, text2, question)
        answer = openai_util.get_result(query)
        # validate answer
        if answer not in ['0', '1', '2']:
            raise InvalidAnswerError
        return eval(answer)