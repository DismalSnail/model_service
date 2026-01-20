import numpy as np
import torch
import torch.nn.functional as F
from tqdm import trange
from torch import nn

from src.model_factory.trainer.metrics import Metric, MultipleMetrics
from src.model_factory.utils.wdtypes import (
    Any,
    List,
    Tuple,
    Union,
    Literal,
    Optional,
    Optimizer,
    DataLoader,
    LRScheduler,
)
from src.model_factory.utils.general_util import to_device, setup_device
from src.model_factory.utils.base_wd_model_component import BaseWDModelComponent

WDModel = Union[nn.Module, BaseWDModelComponent]


class FineTune:

    def __init__(
        self,
        loss_fn: Any,
        metric: Optional[Union[Metric, MultipleMetrics]],
        method: Literal["binary", "regression", "multiclass", "qregression"],
        verbose: int,
    ):
        self.loss_fn = loss_fn
        self.metric = metric
        self.method = method
        self.verbose = verbose

        self.device = setup_device()

    def finetune_all(
        self,
        model: Union[WDModel, nn.ModuleList],
        model_name: str,
        loader: DataLoader,
        n_epochs: int,
        max_lr: Union[float, List[float]],
    ):
        if self.verbose:
            print("Training {} for {} epochs".format(model_name, n_epochs))

        if isinstance(model, nn.ModuleList):

            for i, _model in enumerate(model):

                if isinstance(max_lr, list):
                    _max_lr = max_lr[i]
                else:
                    _max_lr = max_lr

                _model.train()

                self.finetune_one(_model, model_name, loader, n_epochs, _max_lr, idx=i)

        else:
            assert isinstance(max_lr, float)

            self.finetune_one(model, model_name, loader, n_epochs, max_lr)

    def finetune_gradual(  # noqa: C901
        self,
        model: Union[WDModel, nn.ModuleList],
        model_name: str,
        loader: DataLoader,
        last_layer_max_lr: Union[float, List[float]],
        layers: Union[List[nn.Module], List[List[nn.Module]]],
        routine: str,
    ):
        if isinstance(model, nn.ModuleList):

            for i, _model in enumerate(model):

                assert isinstance(layers[i], list)

                self._finetune_gradual_one(
                    _model,
                    model_name,
                    loader,
                    (
                        last_layer_max_lr[i]
                        if isinstance(last_layer_max_lr, list)
                        else last_layer_max_lr
                    ),
                    layers[i],  # type: ignore[arg-type]
                    routine,
                    idx=i,
                )
        else:

            assert isinstance(layers, list)
            assert isinstance(last_layer_max_lr, float)

            self._finetune_gradual_one(
                model,
                model_name,
                loader,
                last_layer_max_lr,
                layers,  # type: ignore[arg-type]
                routine,
            )

    def _finetune_howard(
        self,
        layers: List[nn.Module],
        layers_max_lr: List[float],
        step_size_up: int,
        step_size_down: int,
        model: WDModel,
        model_name: str,
        loader: DataLoader,
        idx: Optional[int] = None,
    ):

        for layer in layers:
            for p in layer.parameters():
                p.requires_grad = False

        params, max_lr, base_lr = [], [], []
        for i, (lr, layer) in enumerate(zip(layers_max_lr, layers)):
            if self.verbose:
                print(
                    "Training {}, layer {} of {}".format(model_name, i + 1, len(layers))
                )

            for p in layer.parameters():
                p.requires_grad = True

            params += [{"params": layer.parameters(), "lr": lr / 10.0}]
            max_lr += [lr]
            base_lr += [lr / 10.0]

            optimizer = torch.optim.AdamW(params)

            scheduler = torch.optim.lr_scheduler.CyclicLR(
                optimizer,
                base_lr=base_lr,
                max_lr=max_lr,
                step_size_up=step_size_up,
                step_size_down=step_size_down,
                cycle_momentum=False,
            )

            self._train(model, model_name, loader, optimizer, scheduler, idx=idx)

    def finetune_felbo(  # noqa: C901
        self,
        layers: List[nn.Module],
        layers_max_lr: List[float],
        step_size_up: int,
        step_size_down: int,
        model: WDModel,
        model_name: str,
        loader: DataLoader,
        idx: Optional[int] = None,
    ):

        for layer in layers:
            for p in layer.parameters():
                p.requires_grad = False

        for i, (lr, layer) in enumerate(zip(layers_max_lr, layers)):
            if self.verbose:
                print(
                    "Training {}, layer {} of {}".format(model_name, i + 1, len(layers))
                )

            for p in layer.parameters():
                p.requires_grad = True

            params, max_lr, base_lr = layer.parameters(), lr, lr / 10.0

            optimizer = torch.optim.AdamW(params)

            scheduler = torch.optim.lr_scheduler.CyclicLR(
                optimizer,
                base_lr=base_lr,
                max_lr=max_lr,
                step_size_up=step_size_up,
                step_size_down=step_size_down,
                cycle_momentum=False,
            )

            self._train(model, model_name, loader, optimizer, scheduler, idx=idx)

            for p in layer.parameters():
                p.requires_grad = False

        if self.verbose:
            print("Training one last epoch...")

        for layer in layers:
            for p in layer.parameters():
                p.requires_grad = True

        params_, max_lr_, base_lr_ = [], [], []
        for lr, layer in zip(layers_max_lr, layers):
            params_ += [{"params": layer.parameters(), "lr": lr / 10.0}]
            max_lr_ += [lr]
            base_lr_ += [lr / 10.0]

        optimizer = torch.optim.AdamW(params_)

        scheduler = torch.optim.lr_scheduler.CyclicLR(
            optimizer,
            base_lr=base_lr_,
            max_lr=max_lr_,
            step_size_up=step_size_up,
            step_size_down=step_size_down,
            cycle_momentum=False,
        )

        self._train(model, model_name, loader, optimizer, scheduler, idx=idx)

    def finetune_one(
        self,
        model: WDModel,
        model_name: str,
        loader: DataLoader,
        n_epochs: int,
        max_lr: float,
        idx: Optional[int] = None,
    ):

        model.train()

        optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr / 10.0)
        step_size_up, step_size_down = self._steps_up_down(len(loader), n_epochs)
        scheduler = torch.optim.lr_scheduler.CyclicLR(
            optimizer,
            base_lr=max_lr / 10.0,
            max_lr=max_lr,
            step_size_up=step_size_up,
            step_size_down=step_size_down,
            cycle_momentum=False,
        )

        self._train(
            model, model_name, loader, optimizer, scheduler, n_epochs=n_epochs, idx=idx
        )

    def _finetune_gradual_one(
        self,
        model: WDModel,
        model_name: str,
        loader: DataLoader,
        last_layer_max_lr: float,
        layers: List[nn.Module],
        routine: str,
        idx: Optional[int] = None,
    ):

        original_setup = {}
        for n, p in model.named_parameters():
            original_setup[n] = p.requires_grad

        model.train()

        layers_max_lr = [last_layer_max_lr] + [
            last_layer_max_lr / (2.5 * n) for n in range(1, len(layers))
        ]

        step_size_up, step_size_down = self._steps_up_down(len(loader))

        if routine == "howard":
            self._finetune_howard(
                layers,
                layers_max_lr,
                step_size_up,
                step_size_down,
                model,
                model_name,
                loader,
                idx=idx,
            )
        elif routine == "felbo":
            self.finetune_felbo(
                layers,
                layers_max_lr,
                step_size_up,
                step_size_down,
                model,
                model_name,
                loader,
                idx=idx,
            )
        else:
            raise ValueError(
                "routine must be one of 'howard' or 'felbo'. Got {}".format(routine)
            )

        for n, p in model.named_parameters():
            p.requires_grad = original_setup[n]

    def _train(  # noqa: C901
        self,
        model: WDModel,
        model_name: str,
        loader: DataLoader,
        optimizer: Optimizer,
        scheduler: LRScheduler,
        n_epochs: int = 1,
        idx: Optional[int] = None,
    ):
        r"""
        Standard Pytorch training loop
        """
        steps = len(loader)
        for epoch in range(n_epochs):
            running_loss = 0.0
            with trange(steps, disable=self.verbose != 1) as t:
                for batch_idx, packed_data in zip(t, loader):
                    if idx is not None:
                        t.set_description(f"epoch {epoch} for {model_name} {idx}")
                    else:
                        t.set_description("epoch %i" % (epoch + 1))

                    try:
                        data, target, _ = packed_data
                    except ValueError:
                        data, target = packed_data

                    if idx is not None:
                        X = to_device(data[model_name][idx], self.device)
                    else:
                        X = to_device(data[model_name], self.device)

                    y = (
                        target.view(-1, 1).float()
                        if self.method not in ["multiclass", "qregression"]
                        else target
                    )
                    y = to_device(y, self.device)

                    optimizer.zero_grad()
                    y_pred = model(X)
                    loss = self.loss_fn(y_pred, y)
                    loss.backward()
                    optimizer.step()
                    scheduler.step()

                    running_loss += loss.item()
                    avg_loss = running_loss / (batch_idx + 1)

                    if self.metric is not None:
                        if self.method == "regression":
                            score = self.metric(y_pred, y)
                        if self.method == "binary":
                            score = self.metric(torch.sigmoid(y_pred), y)
                        if self.method == "qregression":
                            score = self.metric(y_pred, y)
                        if self.method == "multiclass":
                            score = self.metric(F.softmax(y_pred, dim=1), y)
                        t.set_postfix(
                            metrics={k: np.round(v, 4) for k, v in score.items()},
                            loss=avg_loss,
                        )
                    else:
                        t.set_postfix(loss=avg_loss)

    def _steps_up_down(self, steps: int, n_epochs: int = 1) -> Tuple[int, int]:
        # up = round((steps * n_epochs) * 0.1)
        up = max([round((steps * n_epochs) * 0.1), 1])
        down = (steps * n_epochs) - up
        return up, down
