"""Train on the loader's sampled training nodes and evaluate once on its sampled test nodes, without re-sampling.
The split is fixed by the loader's split_seed, so every model trained with the same seed sees the same nodes."""
from local_code.base_class.setting import setting

class Setting_Predefined_Split(setting):
    def load_run_save_evaluate(self):
        loaded_data = self.dataset.load()
        self.method.data = loaded_data
        learned_result = self.method.run()
        self.result.data = learned_result
        self.result.fold_count = None
        self.result.save()
        self.evaluate.data = learned_result
        return self.evaluate.evaluate(), None
