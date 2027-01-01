"""Training logic and trainer classes."""

import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from absl import logging
from datasets import Dataset
from seqeval.metrics import classification_report as seqeval_classification_report
from seqeval.metrics import f1_score as seqeval_f1_score
from seqeval.metrics import precision_score as seqeval_precision_score
from seqeval.metrics import recall_score as seqeval_recall_score
from seqeval.scheme import IOB2
from torch.nn import functional
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    EarlyStoppingCallback,
    PrinterCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

# Import from local modules
try:
    from .callbacks import CleanMetricsCallback
    from .config import (
        TrainingConfig,
        configure_accelerate_device,
        is_tpu_available,
    )
    from .model import (
        MaskedSparseCategoricalCrossEntropy,
        PIIDetectionModel,
    )
except ImportError:
    # Fallback for direct execution
    from callbacks import CleanMetricsCallback
    from config import (
        TrainingConfig,
        configure_accelerate_device,
        is_tpu_available,
    )

    from model import (
        MaskedSparseCategoricalCrossEntropy,
        PIIDetectionModel,
    )


def bucketed_length(length: int, bucket_size: int, max_length: int) -> int:
    """Round length up to the next multiple of bucket_size, capped at max_length.

    Never returns less than length, so over-long batches are padded, not cut.
    """
    rounded = -(-length // bucket_size) * bucket_size
    return max(length, min(rounded, max_length))


def scheduler_specific_kwargs(scheduler_type: str, num_cycles: int) -> dict[str, int]:
    """Kwargs this scheduler type accepts.

    ``num_cycles`` is the hard-restart count. Cosine keeps the transformers
    half-wave (0.5). Linear and polynomial reject the argument.
    """
    if scheduler_type == "cosine_with_restarts":
        return {"num_cycles": num_cycles}
    return {}


def pii_free_overmask_metrics(
    true_labels: list[list[str]], pred_labels: list[list[str]]
) -> dict[str, float]:
    """Over-masking on validation rows with no PII at all.

    Entity F1 sees these rows only as false positives spread over the labels
    they were mistaken for. Returns the share of PII-free rows with any
    predicted entity and the predicted entity tokens per 1,000 tokens.
    """
    rows = masked_rows = tokens = masked_tokens = 0
    for true_seq, pred_seq in zip(true_labels, pred_labels, strict=True):
        if not true_seq or any(tag != "O" for tag in true_seq):
            continue
        rows += 1
        tokens += len(pred_seq)
        row_masked = sum(1 for tag in pred_seq if tag != "O")
        masked_tokens += row_masked
        masked_rows += row_masked > 0
    if rows == 0:
        return {}
    return {
        "eval_pii_free_rows": float(rows),
        "eval_pii_free_overmask_rate": masked_rows / rows,
        "eval_pii_free_masked_per_1k_tokens": 1000 * masked_tokens / max(tokens, 1),
    }


class PIIModelTrainer(Trainer):
    """Custom Trainer for PII detection."""

    def __init__(
        self,
        pii_loss_fn=None,
        layerwise_lr_decay=1.0,
        auxiliary_ce_loss_weight=0.0,
        **kwargs,
    ):
        """
        Initialize PII trainer.

        Args:
            pii_loss_fn: Loss function for PII detection
            layerwise_lr_decay: Multiplicative LR decay per encoder layer (1.0 = disabled)
            auxiliary_ce_loss_weight: Weight for token CE added to the CRF loss
            **kwargs: Additional arguments for Trainer
        """
        super().__init__(**kwargs)
        self.pii_loss_fn = pii_loss_fn
        self.layerwise_lr_decay = layerwise_lr_decay
        self.auxiliary_ce_loss_weight = auxiliary_ce_loss_weight

    def create_optimizer(self):
        """Create optimizer with layer-wise learning rate decay for the encoder."""
        if self.optimizer is not None:
            return self.optimizer

        decay = self.layerwise_lr_decay
        lr = self.args.learning_rate
        wd = self.args.weight_decay
        model = self.model

        if decay >= 1.0:
            # No layer-wise decay — use default behavior
            return super().create_optimizer()

        no_decay = {"bias", "LayerNorm.weight", "layernorm.weight"}

        # Collect encoder layers (works for DeBERTa, BERT, RoBERTa)
        encoder = model.encoder
        encoder_layers = None
        for attr in ("encoder.layer", "layer"):
            obj = encoder
            for part in attr.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            if obj is not None:
                encoder_layers = list(obj)
                break

        if encoder_layers is None:
            logging.warning(
                "Could not detect encoder layers for layer-wise LR decay — "
                "falling back to uniform LR"
            )
            return super().create_optimizer()

        num_layers = len(encoder_layers)
        logging.info(
            f"Applying layer-wise LR decay ({decay}) across {num_layers} encoder layers"
        )

        param_groups = []

        # Encoder embeddings — lowest LR
        embeddings_lr = lr * (decay**num_layers)
        embeddings_params = [
            (n, p)
            for n, p in encoder.named_parameters()
            if p.requires_grad and not any(f"layer.{i}" in n for i in range(num_layers))
        ]
        param_groups.append(
            {
                "params": [
                    p
                    for n, p in embeddings_params
                    if not any(nd in n for nd in no_decay)
                ],
                "lr": embeddings_lr,
                "weight_decay": wd,
            }
        )
        param_groups.append(
            {
                "params": [
                    p for n, p in embeddings_params if any(nd in n for nd in no_decay)
                ],
                "lr": embeddings_lr,
                "weight_decay": 0.0,
            }
        )

        # Encoder layers — LR increases from bottom to top
        for layer_idx, layer in enumerate(encoder_layers):
            layer_lr = lr * (decay ** (num_layers - 1 - layer_idx))
            layer_params = [
                (n, p) for n, p in layer.named_parameters() if p.requires_grad
            ]
            param_groups.append(
                {
                    "params": [
                        p
                        for n, p in layer_params
                        if not any(nd in n for nd in no_decay)
                    ],
                    "lr": layer_lr,
                    "weight_decay": wd,
                }
            )
            param_groups.append(
                {
                    "params": [
                        p for n, p in layer_params if any(nd in n for nd in no_decay)
                    ],
                    "lr": layer_lr,
                    "weight_decay": 0.0,
                }
            )

        # Classification head + CRF — full LR
        head_params = [
            (n, p)
            for n, p in model.named_parameters()
            if p.requires_grad and not n.startswith("encoder.")
        ]
        param_groups.append(
            {
                "params": [
                    p for n, p in head_params if not any(nd in n for nd in no_decay)
                ],
                "lr": lr,
                "weight_decay": wd,
            }
        )
        param_groups.append(
            {
                "params": [
                    p for n, p in head_params if any(nd in n for nd in no_decay)
                ],
                "lr": lr,
                "weight_decay": 0.0,
            }
        )

        # Filter out empty groups
        param_groups = [g for g in param_groups if g["params"]]

        self.optimizer = AdamW(param_groups)
        return self.optimizer

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ):
        """
        Compute PII detection loss.

        Args:
            model: The model being trained
            inputs: Input batch containing input_ids, attention_mask, pii_labels
            return_outputs: Whether to return outputs
            num_items_in_batch: Number of items in batch (optional)

        Returns:
            Loss value (and outputs if return_outputs=True)
        """
        input_ids = inputs.get("input_ids")
        attention_mask = inputs.get("attention_mask")
        pii_labels = inputs.get("pii_labels")

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pii_labels=pii_labels,
        )

        # Use CRF loss for PII if available, otherwise fall back
        if "crf_loss" in outputs:
            loss = outputs["crf_loss"]
            if self.pii_loss_fn is not None and self.auxiliary_ce_loss_weight > 0:
                token_loss = self.pii_loss_fn(outputs["pii_logits"], pii_labels)
                loss = loss + self.auxiliary_ce_loss_weight * token_loss
        elif self.pii_loss_fn is not None:
            loss = self.pii_loss_fn(outputs["pii_logits"], pii_labels)
        else:
            loss = functional.cross_entropy(
                outputs["pii_logits"].view(-1, outputs["pii_logits"].size(-1)),
                pii_labels.view(-1),
                ignore_index=-100,
            )

        return (loss, outputs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """
        Override prediction step to handle PII outputs.

        Args:
            model: The model
            inputs: Input batch
            prediction_loss_only: Whether to only compute loss
            ignore_keys: Keys to ignore

        Returns:
            Tuple of (loss, logits, labels) or (loss, None, None)
        """
        has_labels = "pii_labels" in inputs
        inputs = self._prepare_inputs(inputs)

        with torch.no_grad():
            if has_labels:
                loss, outputs = self.compute_loss(model, inputs, return_outputs=True)
            else:
                loss = None
                outputs = model(**inputs)

        if prediction_loss_only:
            return (loss, None, None)

        pii_logits = outputs.get("pii_logits")
        pii_labels = inputs.get("pii_labels")

        predictions = None
        if pii_logits is not None:
            attention_mask = inputs.get("attention_mask")
            if hasattr(model, "decode") and attention_mask is not None:
                decoded_paths = model.decode(pii_logits, attention_mask)
                # Built on CPU: the paths are Python lists already, and one
                # small host-to-device copy per row is slow on a TPU.
                decoded_predictions = torch.zeros(
                    pii_logits.shape[:2], dtype=torch.long
                )
                for row_idx, path in enumerate(decoded_paths):
                    path_len = min(len(path), decoded_predictions.shape[1])
                    decoded_predictions[row_idx, :path_len] = torch.tensor(
                        path[:path_len], dtype=torch.long
                    )
                predictions = decoded_predictions
            else:
                predictions = pii_logits.detach().cpu()
        labels = pii_labels.detach().cpu() if pii_labels is not None else None

        return (loss, predictions, labels)


class PIITrainer:
    """Main trainer class for PII detection model."""

    def __init__(self, config: TrainingConfig):
        """
        Initialize PII trainer.

        Args:
            config: Training configuration
        """
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        self.model = None
        self.pii_label2id = None
        self.pii_id2label = None
        self.pii_loss_fn = None

        if config.use_wandb:
            try:
                import wandb

                wandb.init(
                    project="pii-detection",
                    name=f"bert-{config.model_name.split('/')[-1]}",
                )
            except Exception as e:
                logging.warning(f"Warning: wandb not available ({e})")
                self.config.use_wandb = False

    def load_label_mappings(self, mappings: dict):
        """Load label mappings from dataset processor."""
        self.pii_label2id = mappings["pii"]["label2id"]
        self.pii_id2label = {int(k): v for k, v in mappings["pii"]["id2label"].items()}
        logging.info(f"✅ Loaded {len(self.pii_label2id)} PII label mappings")

    def initialize_model(self):
        """Initialize the PII detection model."""
        if self.pii_label2id is None:
            raise ValueError("Label mappings must be loaded first")

        num_pii_labels = len(self.pii_label2id)

        # The Trainer seeds only when it is created, after the model: seed here
        # too, or the classifier head and CRF start from unseeded random values
        # and the same seed gives a different run.
        set_seed(self.config.seed)
        self.model = PIIDetectionModel(
            model_name=self.config.model_name,
            num_pii_labels=num_pii_labels,
            id2label_pii=self.pii_id2label,
        )

        # Initialize loss function
        if self.config.use_custom_loss:
            self.pii_loss_fn = MaskedSparseCategoricalCrossEntropy(
                pad_label=-100,
                class_weights=self.config.class_weights,
                num_classes=num_pii_labels,
                reduction="mean",
            )
            logging.info(f"✅ Initialized PII loss ({num_pii_labels} classes)")

        logging.info(f"✅ Model initialized with {num_pii_labels} PII labels")

    def compute_metrics(self, eval_pred) -> dict[str, float]:
        """
        Compute evaluation metrics for PII detection.

        Args:
            eval_pred: EvalPrediction object with predictions and label_ids

        Returns:
            Dictionary of metrics
        """
        predictions = eval_pred.predictions
        label_ids = eval_pred.label_ids

        # Handle different prediction formats
        if isinstance(predictions, dict):
            pii_predictions = predictions.get("pii_logits", predictions)
            pii_labels = (
                label_ids.get("pii_labels")
                if isinstance(label_ids, dict)
                else label_ids
            )
        else:
            pii_predictions = predictions
            pii_labels = label_ids

        # PII detection metrics using seqeval (entity-level). During CRF training,
        # prediction_step returns decoded label IDs. Older/non-CRF paths may still
        # return logits, so keep both formats supported.
        pii_predictions = np.asarray(pii_predictions)
        if pii_predictions.ndim == 3:
            pii_preds = np.argmax(pii_predictions, axis=2)
        elif pii_predictions.ndim == 2:
            pii_preds = pii_predictions.astype(np.int64)
        else:
            raise ValueError(
                f"Unsupported PII prediction shape: {pii_predictions.shape}"
            )

        # Build list-of-lists of BIO tag strings, skipping padding (-100)
        true_labels = []
        pred_labels = []
        for pred_seq, label_seq in zip(pii_preds, pii_labels, strict=True):
            true_seq = []
            pred_seq_tags = []
            for p, label in zip(pred_seq, label_seq, strict=True):
                if label == -100:
                    continue
                true_seq.append(self.pii_id2label.get(int(label), "O"))
                pred_seq_tags.append(self.pii_id2label.get(int(p), "O"))
            true_labels.append(true_seq)
            pred_labels.append(pred_seq_tags)

        # Entity-level metrics (strict span matching)
        pii_f1 = seqeval_f1_score(true_labels, pred_labels, mode="strict", scheme=IOB2)
        pii_precision = seqeval_precision_score(
            true_labels, pred_labels, mode="strict", scheme=IOB2
        )
        pii_recall = seqeval_recall_score(
            true_labels, pred_labels, mode="strict", scheme=IOB2
        )

        # Per-class report
        report = seqeval_classification_report(
            true_labels, pred_labels, scheme=IOB2, output_dict=True
        )

        # Log the full classification report
        report_str = seqeval_classification_report(
            true_labels, pred_labels, scheme=IOB2
        )
        logging.info(f"\n📊 Entity-level Classification Report:\n{report_str}")

        metrics = {
            "eval_pii_f1": pii_f1,
            "eval_pii_precision": pii_precision,
            "eval_pii_recall": pii_recall,
            **pii_free_overmask_metrics(true_labels, pred_labels),
        }

        # Add per-class entity-level metrics from report
        for entity_type, entity_metrics in report.items():
            if isinstance(entity_metrics, dict) and entity_type not in (
                "micro avg",
                "macro avg",
                "weighted avg",
            ):
                safe_label = entity_type.replace("-", "_").replace(" ", "_")
                metrics[f"eval_pii_f1_{safe_label}"] = entity_metrics.get(
                    "f1-score", 0.0
                )
                metrics[f"eval_pii_precision_{safe_label}"] = entity_metrics.get(
                    "precision", 0.0
                )
                metrics[f"eval_pii_recall_{safe_label}"] = entity_metrics.get(
                    "recall", 0.0
                )

        # Add aggregate metrics from report
        for avg_type in ("micro avg", "macro avg", "weighted avg"):
            if avg_type in report:
                safe_avg = avg_type.replace(" ", "_")
                metrics[f"eval_pii_f1_{safe_avg}"] = report[avg_type].get(
                    "f1-score", 0.0
                )
                metrics[f"eval_pii_precision_{safe_avg}"] = report[avg_type].get(
                    "precision", 0.0
                )
                metrics[f"eval_pii_recall_{safe_avg}"] = report[avg_type].get(
                    "recall", 0.0
                )

        # Backward-compatible aliases used by summaries and best-model selection.
        if "macro avg" in report:
            metrics["eval_pii_f1_macro"] = report["macro avg"].get("f1-score", 0.0)
            metrics["eval_pii_precision_macro"] = report["macro avg"].get(
                "precision", 0.0
            )
            metrics["eval_pii_recall_macro"] = report["macro avg"].get("recall", 0.0)
        if "weighted avg" in report:
            metrics["eval_pii_f1_weighted"] = report["weighted avg"].get(
                "f1-score", 0.0
            )
            metrics["eval_pii_precision_weighted"] = report["weighted avg"].get(
                "precision", 0.0
            )
            metrics["eval_pii_recall_weighted"] = report["weighted avg"].get(
                "recall", 0.0
            )

        return metrics

    def train(self, train_dataset: Dataset, val_dataset: Dataset) -> Trainer:
        """
        Train the PII detection model.

        Args:
            train_dataset: Training dataset
            val_dataset: Validation dataset

        Returns:
            Trained Trainer instance
        """
        if self.model is None:
            raise ValueError("Model must be initialized first")

        # max_eval_samples is applied when the split is made
        # (DatasetProcessor._split_train_validation), so rows over the cap train.

        use_static_padding = self.config.static_padding
        if use_static_padding is None:
            use_static_padding = is_tpu_available()
        if use_static_padding:
            logging.info(
                f"✅ Static padding: batches padded to multiples of "
                f"{self.config.pad_bucket_size} (max {self.config.max_sequence_length})"
            )

        # Data collator for PII detection
        def data_collator(features):
            """Collate function with padding."""
            pad_token_id = (
                self.tokenizer.pad_token_id
                if self.tokenizer.pad_token_id is not None
                else 0
            )

            max_length = max(len(f["input_ids"]) for f in features)
            if use_static_padding:
                max_length = bucketed_length(
                    max_length,
                    self.config.pad_bucket_size,
                    self.config.max_sequence_length,
                )

            batch = {}
            padded_input_ids = []
            padded_attention_mask = []
            padded_pii_labels = []

            for f in features:
                seq_len = len(f["input_ids"])
                padding_length = max_length - seq_len

                padded_input_ids.append(
                    f["input_ids"] + [pad_token_id] * padding_length
                )
                padded_attention_mask.append(f["attention_mask"] + [0] * padding_length)
                padded_pii_labels.append(f["pii_labels"] + [-100] * padding_length)

            batch["input_ids"] = torch.tensor(padded_input_ids, dtype=torch.long)
            batch["attention_mask"] = torch.tensor(
                padded_attention_mask, dtype=torch.long
            )
            batch["pii_labels"] = torch.tensor(padded_pii_labels, dtype=torch.long)

            return batch

        # Suppress transformers logging output (we use custom callback)
        import logging as python_logging

        import transformers

        transformers.logging.set_verbosity_error()

        trainer_logger = python_logging.getLogger("transformers.trainer")
        trainer_logger.setLevel(python_logging.ERROR)

        # Must run before TrainingArguments resolves its device
        configure_accelerate_device()

        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            per_device_eval_batch_size=self.config.batch_size * 2,
            warmup_steps=self.config.warmup_steps,
            weight_decay=self.config.weight_decay,
            learning_rate=self.config.learning_rate,
            lr_scheduler_type=self.config.lr_scheduler_type,
            lr_scheduler_kwargs=scheduler_specific_kwargs(
                self.config.lr_scheduler_type,
                self.config.lr_scheduler_num_cycles,
            ),
            bf16=self.config.bf16,
            torch_compile=self.config.torch_compile,
            logging_dir=f"{self.config.output_dir}/logs",
            logging_steps=self.config.logging_steps,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_pii_f1_macro",
            greater_is_better=True,
            report_to=None,
            save_total_limit=3,
            seed=self.config.seed,
            dataloader_pin_memory=False,
            remove_unused_columns=False,
            logging_first_step=False,
            disable_tqdm=True,
            log_level="error",
        )

        # Set up callbacks
        callbacks = []
        callbacks.append(CleanMetricsCallback())

        if self.config.early_stopping_enabled:
            early_stopping_callback = EarlyStoppingCallback(
                early_stopping_patience=self.config.early_stopping_patience,
                early_stopping_threshold=self.config.early_stopping_threshold,
            )
            callbacks.append(early_stopping_callback)
            logging.info(
                f"✅ Early stopping enabled (patience={self.config.early_stopping_patience}, "
                f"threshold={self.config.early_stopping_threshold})"
            )

        # Initialize trainer
        trainer = PIIModelTrainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator,
            compute_metrics=self.compute_metrics,
            pii_loss_fn=self.pii_loss_fn,
            layerwise_lr_decay=self.config.layerwise_lr_decay,
            auxiliary_ce_loss_weight=self.config.auxiliary_ce_loss_weight,
            callbacks=callbacks if callbacks else None,
        )

        # Remove default PrinterCallback that dumps raw dicts to stdout
        trainer.remove_callback(PrinterCallback)

        logging.info("✅ Using PIIModelTrainer")

        # Train
        logging.info("\n🏋️  Starting training...")
        logging.info("=" * 60)
        trainer.train()

        # Save (save_model writes from the main process only; the rest must too,
        # or every data-parallel process writes the same files at once)
        trainer.save_model()
        if trainer.is_world_process_zero():
            self.model.encoder.config._name_or_path = self.config.model_name
            self.model.encoder.config.save_pretrained(self.config.output_dir)
            self.tokenizer.save_pretrained(self.config.output_dir)
        logging.info(
            f"\n✅ Training completed. Model saved to {self.config.output_dir}"
        )

        return trainer

    def evaluate(self, test_dataset: Dataset, trainer: Trainer | None = None) -> dict:
        """
        Evaluate the model on test dataset.

        Args:
            test_dataset: Test dataset
            trainer: Optional trainer instance

        Returns:
            Evaluation results
        """
        if trainer is None:
            raise ValueError("Trainer must be provided for evaluation")

        results = trainer.evaluate()

        logging.info("\n📊 Evaluation Results:")
        logging.info("\n🔍 PII Detection Metrics:")
        pii_metrics = {k: v for k, v in results.items() if k.startswith("eval_pii_")}
        for metric_type in ["f1", "precision", "recall"]:
            metric_keys = [k for k in pii_metrics.keys() if metric_type in k]
            if metric_keys:
                logging.info(f"  {metric_type.upper()}:")
                for key in sorted(metric_keys):
                    if "per_class" not in key and not any(
                        label in key for label in ["B-", "I-"]
                    ):
                        logging.info(f"    {key}: {pii_metrics[key]:.4f}")

        return results

    def save_to_google_drive(self, drive_folder: str = "MyDrive/pii_models"):
        """
        Copy the trained model to Google Drive with timestamp.

        Args:
            drive_folder: Target folder path in Google Drive (relative to mount point)

        Returns:
            Path to saved model in Google Drive
        """
        drive_path = f"/content/drive/{drive_folder}"
        Path(drive_path).mkdir(parents=True, exist_ok=True)

        model_name = Path(self.config.output_dir).name
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name_with_timestamp = f"{model_name}_{timestamp}"
        target_path = Path(drive_path) / model_name_with_timestamp

        logging.info("\n💾 Copying model to Google Drive...")
        logging.info(f"   Source: {self.config.output_dir}")
        logging.info(f"   Target: {target_path}")

        shutil.copytree(self.config.output_dir, target_path)
        logging.info(f"✅ Model successfully saved to Google Drive at {target_path}")

        return target_path
