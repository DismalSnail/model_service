import warnings
from typing import Dict, Tuple, Literal
from src.model_factory.model.mlp import MLP
import torch
from torch import nn, Tensor

from src.model_factory.utils.base_wd_model_component import BaseWDModelComponent
from src.model_factory.utils.get_activation_fn import get_activation_fn
from src.model_factory.utils.wdtypes import Union,Optional,List
warnings.filterwarnings("default", category=UserWarning)


WDModel = Union[nn.Module, nn.Sequential, BaseWDModelComponent]


class WideDeep(nn.Module):
    """
    Wide&Deep算法，支持线性特征与深度学习特征相结合，实现混合数据特征的预测。
    """

    def __init__(
        self,
        wide: Optional[nn.Module] = None,
        deep_text: Optional[
            Union[BaseWDModelComponent, List[BaseWDModelComponent]]
        ] = None,
        deep_head: Optional[BaseWDModelComponent] = None,
        head_hidden_dims: Optional[List[int]] = None,
        head_activation: str = "relu",
        head_dropout: float = 0.1,
        head_linear_first: bool = True,
        head_batch_norm: bool = False,
        head_batch_norm_last: bool = False,
        enforce_positive: bool = False,
        enforce_positive_activation: str = "softplus",
        pred_dim: int = 1,
    ):
        super(WideDeep, self).__init__()

        self._check_inputs(
            wide,
            deep_text=deep_text,
            deep_head=deep_head,
            head_hidden_dims = head_hidden_dims,
            pred_dim = pred_dim,
        )

        # 这个属性最终会被训练器的设备设置覆盖。这里它只是一个“占位符”。.
        self.wd_device: Optional[str] = None

        # ‘pred_dim’ 参数属性只是在deep_head模型中需要使用
        self.pred_dim = pred_dim

        self.enforce_positive = enforce_positive

        # deep_text and deep_head
        self.with_deep_head = deep_head is not None or head_hidden_dims is not None
        # 若没有创建deep_head模型，但是存在‘head_hidden_dims’参数，需要根据参数新建deep_head模型
        if deep_head is None and head_hidden_dims is not None:
            self.deep_head = self._build_deephead(
                deep_text = deep_text,
                head_hidden_dims = head_hidden_dims,
                head_activation = head_activation,
                head_dropout = head_dropout,
                head_batchnorm = head_batch_norm,
                head_batchnorm_last = head_batch_norm_last,
                head_linear_first = head_linear_first,
            )
        elif deep_head is not None:
            self.deep_head = nn.Sequential(
                deep_head, nn.Linear(deep_head.output_dim, self.pred_dim)
            )
        else:
            self.deep_head = None

        # 设置线性特征模型
        self.wide = wide

        # 设置深度文本模型
        self.deep_text = self._set_model_components(
            deep_text=deep_text
        )

        if self.enforce_positive:
            self.enf_pos = get_activation_fn(enforce_positive_activation)

    def forward(
        self,
        x: Dict[str, Union[Tensor, List[Tensor]]],
        y: Optional[Tensor] = None
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:

        wide_out = self._forward_wide(x)
        if self.with_deep_head:
            deep = self._forward_deephead(x, wide_out)
        else:
            deep = self._forward_deep(x, wide_out)

        if self.enforce_positive:
            return self.enf_pos(deep)
        else:
            return deep

    def _build_deep_head(
        self,
        deep_text: Optional[Union[BaseWDModelComponent, List[BaseWDModelComponent]]],
        head_hidden_dims: List[int],
        head_activation: str,
        head_dropout: float,
        head_batch_norm: bool,
        head_batch_norm_last: bool,
        head_linear_first: bool,
    ) -> nn.Sequential:
        deep_dim = 0
        if deep_text is not None:
            if isinstance(deep_text, list):
                for dt in deep_text:
                    deep_dim += dt.output_dim
            else:
                deep_dim += deep_text.output_dim
        head_hidden_dims = [deep_dim] + head_hidden_dims
        deep_head = nn.Sequential(
            MLP(
                head_hidden_dims,
                head_activation,
                head_dropout,
                head_batch_norm,
                head_batch_norm_last,
                head_linear_first,
            ),
            nn.Linear(head_hidden_dims[-1], self.pred_dim),
        )

        return deep_head

    def _set_model_components(  # noqa: C901
        self,
        deep_text: Optional[Union[BaseWDModelComponent, List[BaseWDModelComponent]]],
    ) -> Tuple[
        Optional[Union[nn.ModuleList, WDModel]]
    ]:
        if deep_text is not None:
            deep_text_ = self._set_model_component(deep_text)
        else:
            deep_text_ = None
        return deep_text_

    def _forward_wide(self, x: Dict[str, Union[Tensor, List[Tensor]]]) -> Tensor:
        if self.wide is not None:
            out = self.wide(x["wide"])
        else:
            first_model_mode = list(x.keys())[0]
            if isinstance(x[first_model_mode], list):
                batch_size = x[first_model_mode][0].size(0)
                # Get device from input tensor
                device = x[first_model_mode][0].device
            else:
                # type: ignore[union-attr]
                batch_size = x[first_model_mode].size(0)
                # Get device from input tensor
                device = x[first_model_mode].device

            out = torch.zeros(batch_size, self.pred_dim, device=device)

        return out

    def _forward_deep(
        self, x: Dict[str, Union[Tensor, List[Tensor]]], wide_out: Tensor
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:

        if self.deep_text is not None:
            wide_out = self._forward_component(x, self.deep_text, "deep_text", wide_out)

        res = wide_out

        return res

    def _forward_deep_head(
        self, x: Dict[str, Union[Tensor, List[Tensor]]], wide_out: Tensor
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        # Get device from wide_out
        device = wide_out.device
        deep_side = torch.FloatTensor().to(device)

        if self.deep_text is not None:
            deep_side = self._forward_component_with_head(
                x, self.deep_text, "deep_text", deep_side
            )

        # assertion to avoid type issues
        assert self.deep_head is not None

        deep_side_out = self.deep_head(deep_side)

        res = wide_out.add_(deep_side_out)

        return res

    def _forward_component(
        self,
        x: Dict[str, Union[Tensor, List[Tensor]]],
        component: Union[nn.ModuleList, WDModel],
        component_type: Literal["deep_text"],
        wide_out: Tensor,
    ) -> Tensor:
        if isinstance(component, nn.ModuleList):
            component_out = torch.add(  # type: ignore[call-overload]
                *[cp(x[component_type][i]) for i, cp in enumerate(component)]
            )
        else:
            component_out = component(x[component_type])

        return wide_out.add_(component_out)

    def _forward_component_with_head(
        self,
        x: Dict[str, Union[Tensor, List[Tensor]]],
        component: Union[nn.ModuleList, WDModel],
        component_type: Literal["deep_text"],
        deep_side: Tensor,
    ) -> Tensor:
        if isinstance(component, nn.ModuleList):
            component_out = torch.cat(  # type: ignore[call-overload]
                [cp(x[component_type][i]) for i, cp in enumerate(component)], axis=1
            )
        else:
            component_out = component(x[component_type])

        return torch.cat([deep_side, component_out], axis=1)  # type: ignore[call-overload]

    def _set_model_component(
        self,
        component: Union[BaseWDModelComponent, List[BaseWDModelComponent]]
    ) -> Union[nn.ModuleList, WDModel]:
        if isinstance(component, list):
            component_: Optional[Union[nn.ModuleList, WDModel]] = nn.ModuleList()
            for cp in component:
                if self.with_deep_head or cp.output_dim == 1:
                    component_.append(cp)
                else:
                    component_.append(
                        nn.Sequential(cp, nn.Linear(cp.output_dim, self.pred_dim))
                    )
        elif self.with_deep_head or component.output_dim == 1:
            component_ = component
        else:
            component_ = nn.Sequential(
                component, nn.Linear(component.output_dim, self.pred_dim)
            )

        return component_

    @staticmethod  # noqa: C901
    def _check_inputs(  # noqa: C901
        wide,
        deep_text,
        deep_head,
        head_hidden_dims,
        pred_dim,
    ):
        # 线性特征不为空
        if wide is not None:
            assert wide.wide_linear.weight.size(1) == pred_dim, (
                "the 'pred_dim' of the wide component ({}) must be equal to the 'pred_dim' "
                "of the deep component and the overall model itself ({})".format(
                    wide.wide_linear.weight.size(1), pred_dim
                )
            )
        # 深度文本训练不为空
        if deep_text is not None:
            err_msg = "深度文本学习模型(deep_text)必须含有 'output_dim' 属性或配置."
            # 若deep_text为一个模型列表
            if isinstance(deep_text, list):
                all_have_output_dim = all(hasattr(dt, "output_dim") for dt in deep_text)
                if not all_have_output_dim:
                    raise AttributeError(err_msg)
            else:
                if not hasattr(deep_text, "output_dim"):
                    raise AttributeError(err_msg)
                if deep_text.output_dim == 1:
                    assert pred_dim == 1, "若‘output_dim’参数为 1，那么‘pred_dim’参数也一定为 1"
        # 处理deep_head模型参数
        if deep_head is not None and head_hidden_dims is not None:
            raise ValueError(
                 "‘deep_head’ 和 ‘head_hidden_dims’ 不能同时为空"
            )
        if (
            head_hidden_dims is not None
            and not deep_text
        ):
            raise ValueError(
                "如果 ‘head_hidden_dims’ 不为空，那么至少需要有一个深度组件"
            )
        if deep_head is not None:
            if not hasattr(deep_head, "output_dim"):
                raise AttributeError(
                    "和其他传入‘WideDeep’ 的自定义模型一样，‘deep_head’ 必须具有 ‘output_dim’ 属性或方法。"
                )
            deep_head_inp_feat = next(deep_head.parameters()).size(1)
            output_dim = 0
            if deep_head is not None:
                if isinstance(deep_head, list):
                    for dt in deep_head:
                        output_dim += dt.output_dim
                else:
                    output_dim += deep_head.output_dim
            if deep_head_inp_feat != output_dim:
                warnings.warn(
                    "使用了一个自定义的 ‘deep_head’ ，但似乎其输入特征与深度组件的输出不匹配。",
                    UserWarning,
                )
