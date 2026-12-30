    ]


def build_optimizers(model, lr=3e-4, weight_decay=0.01, config=None):
    """Create AdamW for dense weights and Adam for tables. Skip frozen groups."""
    groups = optimizer_groups(model, lr, weight_decay, config)
    dense = [g for g in groups if g["group_name"] != "lngram_tables"]
    tables = [g for g in groups if g["group_name"] == "lngram_tables"]
    opts = {}
    if dense:
        opts["dense"] = torch.optim.AdamW(dense, lr=lr, weight_decay=weight_decay)
    if tables:
        opts["tables"] = torch.optim.Adam(tables, lr=tables[0]["lr"])
    return opts


def __getattr__(name):
    # Keep the standalone module independent of the optional training stack.
    if name != "LngramTrainer":
        raise AttributeError(name)
    from transformers import Trainer

    class LngramTrainer(Trainer):
        """Trainer adapter using AdamW with zero decay on the table group."""

        def __init__(self, *args, lngram_optimizer_config=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.lngram_optimizer_config = lngram_optimizer_config or LngramOptimizerConfig()

        def _build_optimizer_grouped_parameters(self):
            return optimizer_groups(
                self.model,
                self.args.learning_rate,
                self.args.weight_decay,
                self.lngram_optimizer_config,
            )

        def create_optimizer(self):
            if self.optimizer is None:
                self.optimizer = torch.optim.AdamW(
                    self._build_optimizer_grouped_parameters(),
                    lr=self.args.learning_rate,
                    betas=(self.args.adam_beta1, self.args.adam_beta2),
                    eps=self.args.adam_epsilon,
                )
            return self.optimizer

    globals()[name] = LngramTrainer
    return LngramTrainer
