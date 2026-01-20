
from src.model_factory.utils.get_activation_fn import get_activation_fn
from src.model_factory.utils.wdtypes import List,Optional,Union, Tensor

from torch import nn


class MLP(nn.Module):
    """
    MLP（多层感知机）是一种前馈神经网络，由输入层、至少一个隐藏层和输出层组成，每层神经元通过加权连接，并使用非线性激活函数（如ReLU）进行信息处理。
    其核心在于通过多层非线性变换学习复杂的数据表示，理论上一个三层的MLP就能完成任意复杂的映射，适用于分类、回归等任务。
    """
    def __init__(
        self,
        d_hidden: List[int],
        activation: str,
        dropout: Optional[Union[float, List[float]]],
        batch_norm: bool,
        batch_norm_last: bool,
        linear_first: bool,
    ):
        super(MLP, self).__init__()

        if dropout is None:
            _dropout: List[float] = [0.0] * len(d_hidden)
        elif isinstance(dropout, float):
            _dropout = [dropout] * len(d_hidden)
        else:
            assert isinstance(
                dropout, list
            ), "If not None, dropout must be a float or a list of floats"
            _dropout = dropout

        self.mlp = nn.Sequential()
        for i in range(1, len(d_hidden)):
            self.mlp.add_module(
                "dense_layer_{}".format(i - 1),
                dense_layer(
                    d_hidden[i - 1],
                    d_hidden[i],
                    activation,
                    _dropout[i - 1],
                    batch_norm and (i != len(d_hidden) - 1 or batch_norm_last),
                    linear_first,
                ),
            )

    def forward(self, x: Tensor) -> Tensor:
        return self.mlp(x)

def dense_layer(
    inp: int,
    out: int,
    activation: str,
    p: float,
    bn: bool,
    linear_first: bool,
):
    # This is basically the LinBnDrop class at the fastai library
    act_fn = get_activation_fn(activation)
    layers = [nn.BatchNorm1d(out if linear_first else inp)] if bn else []
    if p != 0:
        # type: ignore[arg-type]
        layers.append(nn.Dropout(p))
    lin = [nn.Linear(inp, out, bias=not bn), act_fn]
    layers = lin + layers if linear_first else layers + lin
    return nn.Sequential(*layers)