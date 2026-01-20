import asyncio

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import trange
from torch import nn
from torchmetrics import Metric as TorchMetric
from torch.utils.data import DataLoader

from src.model_factory.model.loss.losses import ZILNLoss
from src.model_factory.trainer.metrics import Metric
from src.model_factory.utils.wdtypes import (
    Any,
    Dict,
    List,
    Tuple,
    Union,
    Tensor,
    Literal,
    Optional,
    WideDeep,
    Optimizer,
    Transforms,
    LRScheduler,
)
from src.model_factory.utils.callbacks import Callback
from src.model_factory.utils.general_util import alias, to_device
from src.model_factory.utils.trainer_util import (save_epoch_logs,wd_train_val_split,print_loss_and_metric)

from src.model_factory.loader.dataloaders import CustomDataLoader
from src.model_factory.datasets.wide_deep_dataset import WideDeepDataset


from src.model_factory.trainer.initializers import Initializer
from src.model_factory.trainer.base_trainer import BaseTrainer

from src.model_factory.trainer.finetune import FineTune
from src.model_service.config.database import AsyncSessionLocal
from src.model_service.dao.tb_vista_model_task_dao import TbVistaModelTaskDao


class Trainer(BaseTrainer):

    @alias(
        "objective",
        ["loss_function", "loss_fn", "loss", "cost_function", "cost_fn", "cost"],
    )
    @alias("metrics", ["train_metrics"])
    def __init__(
        self,
        model: WideDeep,
        objective: str,
        custom_loss_function: Optional[nn.Module] = None,
        optimizers: Optional[
            Union[Optimizer, Dict[str, Union[Optimizer, List[Optimizer]]]]
        ] = None,
        lr_schedulers: Optional[
            Union[LRScheduler, Dict[str, Union[LRScheduler, List[LRScheduler]]]]
        ] = None,
        initializers: Optional[
            Union[Initializer, Dict[str, Union[Initializer, List[Initializer]]]]
        ] = None,
        transforms: Optional[List[Transforms]] = None,
        callbacks: Optional[List[Callback]] = None,
        metrics: Optional[Union[List[Metric], List[TorchMetric]]] = None,
        eval_metrics: Optional[Union[List[Metric], List[TorchMetric]]] = None,
        verbose: int = 1,
        seed: int = 1,
        **kwargs,
    ):
        super().__init__(
            model=model,
            objective=objective,
            custom_loss_function=custom_loss_function,
            optimizers=optimizers,
            lr_schedulers=lr_schedulers,
            initializers=initializers,
            transforms=transforms,
            callbacks=callbacks,
            metrics=metrics,
            eval_metrics=eval_metrics,
            verbose=verbose,
            seed=seed,
            **kwargs,
        )

    @alias("finetune", ["warmup"])
    @alias("train_dataloader", ["custom_dataloader"])
    @alias("eval_dataloader", ["custom_eval_dataloader"])
    async def fit(  # noqa: C901
        self,
        x_wide: Optional[np.ndarray] = None,
        x_text: Optional[Union[np.ndarray, List[np.ndarray]]] = None,
        x_train: Optional[Dict[str, Union[np.ndarray, List[np.ndarray]]]] = None,
        x_val: Optional[Dict[str, Union[np.ndarray, List[np.ndarray]]]] = None,
        val_split: Optional[float] = None,
        target: Optional[np.ndarray] = None,
        n_epochs: int = 1,
        validation_freq: int = 1,
        batch_size: int = 32,
        train_dataloader: Optional[CustomDataLoader] = None,
        eval_dataloader: Optional[CustomDataLoader] = None,
        feature_importance_sample_size: Optional[int] = None,
        finetune: bool = False,
        stop_after_finetuning: bool = False,
        task_id: int = None,
        **kwargs
    ):
        dataloader_args, finetune_args = self._extract_kwargs(kwargs)
        self.batch_size = batch_size
        train_set, eval_set = wd_train_val_split(
            self.seed,
            self.method,  # type: ignore
            x_wide,
            x_text,
            x_train,
            x_val,
            val_split,
            target,
            self.transforms,
        )
        train_loader = self._set_dataloader(
            train_dataloader, train_set, batch_size, dataloader_args
        )
        eval_loader = (
            self._set_dataloader(eval_dataloader, eval_set, batch_size, dataloader_args)
            if eval_set is not None
            else None
        )

        if finetune:
            self.with_finetuning: bool = True
            self._do_finetune(train_loader, **finetune_args)
            if self.verbose and not stop_after_finetuning:
                print(
                    "Fine-tuning (or warmup) of individual components completed. "
                    "Training the whole model for {} epochs".format(n_epochs)
                )
        else:
            self.with_finetuning = False

        if stop_after_finetuning:
            if self.verbose:
                print("Stopping after finetuning")
            return

        self.callback_container.on_train_begin(
            {
                "batch_size": batch_size,
                "train_steps": len(train_loader),
                "n_epochs": n_epochs,
            }
        )
        for epoch in range(n_epochs):
            epoch_logs =  await self._train_epoch(train_loader, epoch)
            if eval_loader is not None and epoch % validation_freq == (
                validation_freq - 1
            ):
                epoch_logs, on_epoch_end_metric = self._eval_epoch(
                    eval_loader, epoch_logs
                )
            else:
                on_epoch_end_metric = None
                if self.reducelronplateau:
                    raise NotImplementedError(
                        "ReduceLROnPlateau scheduler can be used only with validation data."
                    )
            self.callback_container.on_epoch_end(epoch, epoch_logs, on_epoch_end_metric)
            if self.early_stop:
                # self.callback_container.on_train_end(epoch_logs)
                break
            if task_id:
                processing_num = ((epoch + 1) / n_epochs)
                await self.update_processing(task_id=task_id, processing_num=processing_num)

        self.callback_container.on_train_end(epoch_logs)
        self._restore_best_weights()
        self.model.train()

    def predict(  # type: ignore[override, return]
        self,
        x_wide: Optional[np.ndarray] = None,
        x_text: Optional[Union[np.ndarray, List[np.ndarray]]] = None,
        x_test: Optional[Dict[str, Union[np.ndarray, List[np.ndarray]]]] = None,
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        preds_l = self._predict(x_wide, x_text, x_test, batch_size)
        if self.method == "regression":
            return np.vstack(preds_l).squeeze(1)
        if self.method == "binary":
            preds = np.vstack(preds_l).squeeze(1)
            return (preds > 0.5).astype("int")
        if self.method == "qregression":
            return np.vstack(preds_l)
        if self.method == "multiclass":
            preds = np.vstack(preds_l)
            return np.argmax(preds, 1)  # type: ignore[return-value]
        if self.method == "multitarget":
            if self.loss_fn.__class__.__name__ in [
                "MultiTargetClassificationLoss",
                "MutilTargetRegressionAndClassificationLoss",
            ]:
                raise ValueError(
                    "MultiTargetClassificationLoss and MutilTargetRegressionAndClassificationLoss "
                    "are not supported by predict method. Please use predict_proba method instead."
                )
            return np.vstack(preds_l)

    def predict_uncertainty(  # type: ignore[return]
        self,
        x_wide: Optional[np.ndarray] = None,
        x_text: Optional[Union[np.ndarray, List[np.ndarray]]] = None,
        x_test: Optional[Dict[str, Union[np.ndarray, List[np.ndarray]]]] = None,
        batch_size: Optional[int] = None,
        uncertainty_granularity: int = 1000,
    ) -> np.ndarray:

        preds_l = self._predict(
            x_wide,
            x_text,
            x_test,
            batch_size,
            uncertainty_granularity,
            uncertainty=True,
        )
        preds = np.vstack(preds_l)
        samples_num = int(preds.shape[0] / uncertainty_granularity)
        if self.method == "regression":
            preds = preds.squeeze(1)
            preds = preds.reshape((uncertainty_granularity, samples_num))
            return np.array(
                (
                    preds.max(axis=0),
                    preds.min(axis=0),
                    preds.mean(axis=0),
                    preds.std(axis=0),
                )
            ).T
        if self.method == "qregression":
            raise ValueError(
                "Currently predict_uncertainty is not supported for qregression method"
            )
        if self.method == "binary":
            preds = preds.squeeze(1)
            preds = preds.reshape((uncertainty_granularity, samples_num))
            preds = preds.mean(axis=0)
            probs = np.zeros([preds.shape[0], 3])
            probs[:, 0] = 1 - preds
            probs[:, 1] = preds
            return probs
        if self.method == "multiclass":
            preds = preds.reshape(uncertainty_granularity, samples_num, preds.shape[1])
            preds = preds.mean(axis=0)
            preds = np.hstack((preds, np.vstack(np.argmax(preds, 1))))
            return preds

        if self.method == "multitarget":
            raise ValueError(
                "Currently predict_uncertainty is not supported for multitarget method"
            )

    def predict_proba(  # type: ignore[override, return]  # noqa: C901
        self,
        x_wide: Optional[np.ndarray] = None,
        x_text: Optional[Union[np.ndarray, List[np.ndarray]]] = None,
        x_test: Optional[Dict[str, Union[np.ndarray, List[np.ndarray]]]] = None,
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        preds_l = self._predict(x_wide, x_text, x_test, batch_size)
        if self.method == "binary":
            preds = np.vstack(preds_l).squeeze(1)
            probs = np.zeros([preds.shape[0], 2])
            probs[:, 0] = 1 - preds
            probs[:, 1] = preds
            return probs
        if self.method == "multiclass":
            return np.vstack(preds_l)
        if self.method == "multitarget":
            return np.vstack(preds_l)

    def data_predict(
        self,
        x_wide: Optional[np.ndarray] = None,
        x_text: Optional[Union[np.ndarray, List[np.ndarray]]] = None,
        x_test: Optional[Dict[str, Union[np.ndarray, List[np.ndarray]]]] = None,
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        preds_l = self._data_predict(x_wide, x_text, x_test, batch_size)
        if self.method == "binary":
            preds = np.vstack(preds_l).squeeze(1)
            probs = np.zeros([preds.shape[0], 2])
            probs[:, 0] = 1 - preds
            probs[:, 1] = preds
            return probs
        if self.method == "multiclass":
            return np.vstack(preds_l)
        if self.method == "multitarget":
            return np.vstack(preds_l)

    def save(
        self,
        path: str,
        save_state_dict: bool = False,
        save_optimizer: bool = False,
        model_filename: str = "wd_model.pt",
    ):
        self._save_history(path)

        self._save_model_and_optimizer(
            path, save_state_dict, save_optimizer, model_filename
        )

    def _set_dataloader(
        self,
        dataloader: Optional[CustomDataLoader],
        dataset: WideDeepDataset,
        batch_size: int,
        dataloader_args: Dict[str, Any],
    ) -> Union[DataLoader, CustomDataLoader]:
        if dataloader is not None:
            dataloader.set_dataset(dataset)
            return dataloader
        else:
            # var name 'loader' to avoid reassigment and type errors
            loader = DataLoader(
                dataset=dataset,
                batch_size=batch_size,
                num_workers= 0,
                # num_workers=self.num_workers,
                **dataloader_args,
            )
        return loader

    @alias("n_epochs", ["finetune_epochs", "warmup_epochs"])
    @alias("max_lr", ["finetune_max_lr", "warmup_max_lr"])
    def _do_finetune(
        self,
        loader: DataLoader,
        n_epochs: int = 5,
        max_lr: float = 0.01,
        routine: Literal["howard", "felbo"] = "howard",
        deep_text_gradual: bool = False,
        deep_text_layers: Optional[Union[List[nn.Module], List[List[nn.Module]]]] = None,
        deep_text_max_lr: Union[float, List[float]] = 0.01
    ):
        r"""
        Simple wrap-up to individually fine-tune model components
        """

        if isinstance(self.model, torch.nn.DataParallel):
            wide_component = (
                torch.nn.DataParallel(self.model.module.wide)
                if self.model.module.wide
                else None
            )
            deep_text_component = (
                torch.nn.DataParallel(self.model.module.deep_text)
                if self.model.module.deep_text
                else None
            )
            deep_head_component = (
                torch.nn.DataParallel(self.model.module.deep_head)
                if self.model.module.deep_head
                else None
            )
        else:
            wide_component = self.model.wide if self.model.wide else None
            deep_text_component = self.model.deep_text if self.model.deep_text else None

            deep_head_component = self.model.deep_head if self.model.deep_head else None

        if deep_head_component is not None:
            raise ValueError(
                "Currently warming up is only supported without a fully connected 'deep_head'"
            )

        finetuner = FineTune(self.loss_fn, self.metric, self.method, self.verbose)  # type: ignore[arg-type]
        if wide_component:
            finetuner.finetune_all(wide_component, "wide", loader, n_epochs, max_lr)

        if deep_text_component:
            if deep_text_gradual:
                assert (
                    deep_text_layers is not None
                ), "deep_text_layers must be passed if deep_text_gradual=True"
                finetuner.finetune_gradual(
                    deep_text_component,
                    "deep_text",
                    loader,
                    deep_text_max_lr,
                    deep_text_layers,
                    routine,
                )
            else:
                finetuner.finetune_all(
                    deep_text_component, "deep_text", loader, n_epochs, max_lr
                )

    async def _train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int
    ):
        epoch_logs: Dict[str, float] = {}
        self.callback_container.on_epoch_begin(epoch, logs=epoch_logs)
        self.train_running_loss = 0.0

        train_steps = len(train_loader)
        with trange(train_steps, disable=self.verbose != 1) as t:
            for batch_idx, (data, targett) in zip(t, train_loader):
                t.set_description("epoch %i" % (epoch + 1))
                train_score, train_loss = self._train_step(data, targett, batch_idx)
                print_loss_and_metric(t, train_loss, train_score)
                self.callback_container.on_batch_end(batch=batch_idx)

        epoch_logs = save_epoch_logs(epoch_logs, train_loss, train_score, "train")

        return epoch_logs

    async def update_processing(self, task_id:int, processing_num:int):
        """
        更新训练进度
        :param task_id:
        :param processing_num:
        :return:
        """
        async with AsyncSessionLocal() as query_db:
            try:
                # 生成模型
                await TbVistaModelTaskDao.update_model_task_status(db=query_db, task_id=task_id,processing_num=processing_num)
                # 提交更新SQL
                await query_db.commit()
            except Exception as e:
                await query_db.rollback()
                raise e
            finally:
                await query_db.close()



    def _train_step(
        self,
        data: Dict[str, Union[Tensor, List[Tensor]]],
        target: Tensor,
        batch_idx: int,
    ):

        self.model.train()

        x: Dict[str, Union[Tensor, List[Tensor]]] = {}
        for k, v in data.items():
            if isinstance(v, list):
                x[k] = [to_device(i, self.device) for i in v]
            else:
                x[k] = to_device(v, self.device)
        y = (
            target.view(-1, 1).float()
            if self.method not in ["multiclass", "qregression", "multitarget"]
            else target
        )
        y = to_device(y, self.device)

        self.optimizer.zero_grad()

        y_pred = self.model(x)

        loss = self.loss_fn(y_pred, y)
        score = self._get_score(y_pred, y, is_train=True)

        loss.backward()
        self.optimizer.step()

        self.train_running_loss += loss.item()
        avg_loss = self.train_running_loss / (batch_idx + 1)

        return score, avg_loss

    def _eval_epoch(
        self,
        eval_loader: DataLoader,
        epoch_logs: Dict[str, float],
    ) -> Tuple[Dict[str, float], Optional[float]]:
        self.callback_container.on_eval_begin()
        self.valid_running_loss = 0.0

        eval_steps = len(eval_loader)
        with trange(eval_steps, disable=self.verbose != 1) as v:
            for i, (data, targett) in zip(v, eval_loader):
                v.set_description("valid")
                val_score, val_loss = self._eval_step(data, targett, i)
                print_loss_and_metric(v, val_loss, val_score)

        epoch_logs = save_epoch_logs(epoch_logs, val_loss, val_score, "val")

        if self.reducelronplateau:
            if self.reducelronplateau_criterion == "loss":
                on_epoch_end_metric = val_loss
            else:
                on_epoch_end_metric = val_score[self.reducelronplateau_criterion]
        else:
            on_epoch_end_metric = None

        return epoch_logs, on_epoch_end_metric

    def _eval_step(
        self,
        data: Dict[str, Union[Tensor, List[Tensor]]],
        target: Tensor,
        batch_idx: int,
    ):
        self.model.eval()
        with torch.no_grad():
            x: Dict[str, Union[Tensor, List[Tensor]]] = {}
            for k, v in data.items():
                if isinstance(v, list):
                    x[k] = [to_device(i, self.device) for i in v]
                else:
                    x[k] = to_device(v, self.device)
            y = (
                target.view(-1, 1).float()
                if self.method not in ["multiclass", "qregression", "multitarget"]
                else target
            )
            y = to_device(y, self.device)

            y_pred = self.model(x)

            score = self._get_score(y_pred, y, is_train=False)
            loss = self.loss_fn(y_pred, y)

            self.valid_running_loss += loss.item()
            avg_loss = self.valid_running_loss / (batch_idx + 1)

        self.model.train()
        return score, avg_loss

    def _get_score(
        self, y_pred: Tensor, y: Tensor, is_train: bool
    ) -> Optional[Dict[str, float]]:

        score = None
        metric = None

        if self.metric and not self.eval_metric:
            metric = self.metric
        elif self.metric and self.eval_metric:
            metric = self.metric if is_train else self.eval_metric
        elif not self.metric and self.eval_metric:
            metric = None if is_train else self.eval_metric

        if metric is not None:
            if self.method == "regression":
                score = metric(y_pred, y)
            if self.method == "binary":
                score = metric(torch.sigmoid(y_pred), y)
            if self.method == "qregression":
                score = metric(y_pred, y)
            if self.method == "multiclass":
                score = metric(F.softmax(y_pred, dim=1), y)
        return score

    def _data_predict(  # type: ignore[override, return]  # noqa: C901
        self,
        model:nn.Module = None,
        x_wide: Optional[np.ndarray] = None,
        x_text: Optional[Union[np.ndarray, List[np.ndarray]]] = None,
        x_test: Optional[Dict[str, Union[np.ndarray, List[np.ndarray]]]] = None,
        batch_size: Optional[int] = None,
        uncertainty_granularity: int = 1000,
        uncertainty: bool = False,
    ) -> List:

        if x_test is not None:
            test_set = WideDeepDataset(**x_test)  # type: ignore[arg-type]
        else:
            load_dict: Dict[str, Union[np.ndarray, List[np.ndarray]]] = {}
            if x_wide is not None:
                load_dict = {"x_wide": x_wide}
            if x_text is not None:
                load_dict.update({"x_text": x_text})
            test_set = WideDeepDataset(**load_dict)  # type: ignore[arg-type]

        if not hasattr(self, "batch_size"):
            assert batch_size is not None, (
                "'batch_size' has not be previosly set in this Trainer and must be"
                " specified via the 'batch_size' argument in this predict call"
            )
            self.batch_size = batch_size

        test_loader = DataLoader(
            dataset=test_set,
            batch_size=self.batch_size,
            num_workers= 0,
            # num_workers=self.num_workers,
            shuffle=False,
        )
        test_steps = (len(test_loader.dataset) // test_loader.batch_size) + 1  # type: ignore[arg-type]

        model.eval()
        preds_l = []

        if uncertainty:
            for m in model.modules():
                if m.__class__.__name__.startswith("Dropout"):
                    m.train()
            prediction_iters = uncertainty_granularity
        else:
            prediction_iters = 1

        with torch.no_grad():
            with trange(uncertainty_granularity, disable=uncertainty is False) as t:
                for _, _ in zip(t, range(prediction_iters)):
                    t.set_description("predict_UncertaintyIter")

                    with trange(
                        test_steps, disable=self.verbose != 1 or uncertainty is True
                    ) as tt:
                        for _, data in zip(tt, test_loader):
                            tt.set_description("predict")
                            x: Dict[str, Union[Tensor, List[Tensor]]] = {}
                            for k, v in data.items():
                                if isinstance(v, list):
                                    x[k] = [to_device(i, self.device) for i in v]
                                else:
                                    x[k] = to_device(v, self.device)
                            preds = (
                                model(x)
                            )
                            if self.method == "binary":
                                preds = torch.sigmoid(preds)
                            if self.method == "multiclass":
                                preds = F.softmax(preds, dim=1)
                            if self.method == "regression" and isinstance(
                                self.loss_fn, ZILNLoss
                            ):
                                preds = self._predict_ziln(preds)
                            preds = preds.cpu().data.numpy()
                            preds_l.append(preds)
        model.train()
        return preds_l

    def _predict(  # type: ignore[override, return]  # noqa: C901
        self,
        x_wide: Optional[np.ndarray] = None,
        x_text: Optional[Union[np.ndarray, List[np.ndarray]]] = None,
        x_test: Optional[Dict[str, Union[np.ndarray, List[np.ndarray]]]] = None,
        batch_size: Optional[int] = None,
        uncertainty_granularity: int = 1000,
        uncertainty: bool = False,
    ) -> List:

        if x_test is not None:
            test_set = WideDeepDataset(**x_test)  # type: ignore[arg-type]
        else:
            load_dict: Dict[str, Union[np.ndarray, List[np.ndarray]]] = {}
            if x_wide is not None:
                load_dict = {"x_wide": x_wide}
            if x_text is not None:
                load_dict.update({"x_text": x_text})
            test_set = WideDeepDataset(**load_dict)  # type: ignore[arg-type]

        if not hasattr(self, "batch_size"):
            assert batch_size is not None, (
                "'batch_size' has not be previosly set in this Trainer and must be"
                " specified via the 'batch_size' argument in this predict call"
            )
            self.batch_size = batch_size

        test_loader = DataLoader(
            dataset=test_set,
            batch_size=self.batch_size,
            num_workers= 0,
            # num_workers=self.num_workers,
            shuffle=False,
        )
        test_steps = (len(test_loader.dataset) // test_loader.batch_size) + 1  # type: ignore[arg-type]

        self.model.eval()
        preds_l = []

        if uncertainty:
            for m in self.model.modules():
                if m.__class__.__name__.startswith("Dropout"):
                    m.train()
            prediction_iters = uncertainty_granularity
        else:
            prediction_iters = 1

        with torch.no_grad():
            with trange(uncertainty_granularity, disable=uncertainty is False) as t:
                for _, _ in zip(t, range(prediction_iters)):
                    t.set_description("predict_UncertaintyIter")

                    with trange(
                        test_steps, disable=self.verbose != 1 or uncertainty is True
                    ) as tt:
                        for _, data in zip(tt, test_loader):
                            tt.set_description("predict")
                            x: Dict[str, Union[Tensor, List[Tensor]]] = {}
                            for k, v in data.items():
                                if isinstance(v, list):
                                    x[k] = [to_device(i, self.device) for i in v]
                                else:
                                    x[k] = to_device(v, self.device)
                            preds = (
                                self.model(x)
                            )
                            if self.method == "binary":
                                preds = torch.sigmoid(preds)
                            if self.method == "multiclass":
                                preds = F.softmax(preds, dim=1)
                            if self.method == "regression" and isinstance(
                                self.loss_fn, ZILNLoss
                            ):
                                preds = self._predict_ziln(preds)
                            preds = preds.cpu().data.numpy()
                            preds_l.append(preds)
        self.model.train()
        return preds_l

    @staticmethod
    def _predict_ziln(preds: Tensor) -> Tensor:
        # Legacy implementation. It will be removed in future versions
        """Calculates predicted mean of zero inflated lognormal logits.

        Adjusted implementaion of `code
        <https://github.com/google/lifetime_value/blob/master/lifetime_value/zero_inflated_lognormal.py>`

        Arguments:
            preds: [batch_size, 3] tensor of logits.
        Returns:
            ziln_preds: [batch_size, 1] tensor of predicted mean.
        """
        positive_probs = torch.sigmoid(preds[..., :1])
        loc = preds[..., 1:2]
        scale = F.softplus(preds[..., 2:])
        ziln_preds = positive_probs * torch.exp(loc + 0.5 * torch.square(scale))
        return ziln_preds

    @staticmethod
    def _extract_kwargs(kwargs):
        dataloader_params = [
            "shuffle",
            "sampler",
            "batch_sampler",
            "num_workers",
            "collate_fn",
            "pin_memory",
            "drop_last",
            "timeout",
            "worker_init_fn",
            "generator",
            "prefetch_factor",
            "persistent_workers",
            "oversample_mul",
            "pin_memory",
        ]
        finetune_params = [
            "n_epochs",
            "finetune_epochs",
            "warmup_epochs",
            "max_lr",
            "finetune_max_lr",
            "warmup_max_lr",
            "routine",
            "deeptabular_gradual",
            "deeptabular_layers",
            "deeptabular_max_lr",
            "deep_text_gradual",
            "deep_text_layers",
            "deep_text_max_lr",
            "deepimage_gradual",
            "deepimage_layers",
            "deepimage_max_lr",
        ]

        dataloader_args, finetune_args = {}, {}
        for k, v in kwargs.items():
            if k in dataloader_params:
                dataloader_args[k] = v
            if k in finetune_params:
                finetune_args[k] = v

        return dataloader_args, finetune_args

