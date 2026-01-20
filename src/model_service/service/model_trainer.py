
import json
import os

from pandas import DataFrame

from src.model_factory.trainer.trainer import Trainer
from src.model_factory.model.basic_rnn import BasicRNN
from src.model_factory.model.wide_deep import WideDeep

from src.model_factory.trainer.metrics import F1Score, Accuracy
from src.model_factory.preprocessing.text_preprocessor import TextPreprocessor
from src.model_service.utils.time_format_util import get_standardized_time


class ModelTrainer:
    """"
    模型训练线程处理器
    """


    def __init__(self, data:DataFrame, param:dict = dict()):
        self.data = data
        # 定义训练参数
        self.max_vocab   = param['max_vocab']   if 'max_vocab'   in param else 30000
        self.min_freq    = param['min_freq']    if 'min_freq'    in param else 2
        self.maxlen      = param['maxlen']      if 'maxlen'      in param else 120
        self.n_cpus      = param['n_cpus']      if 'n_cpus'      in param else 1
        self.embed_dim   = param['embed_dim']   if 'embed_dim'   in param else 300
        self.hidden_dim  = param['hidden_dim']  if 'hidden_dim'  in param else 256
        self.n_layers    = param['n_layers']    if 'n_layers'    in param else 2
        self.rnn_dropout = param['rnn_dropout'] if 'rnn_dropout' in param else 0.2
        self.n_epochs    = param['n_epochs']    if 'n_epochs'    in param else 50
        self.batch_size  = param['batch_size']  if 'batch_size'  in param else 256
        # 定义文本预处理器
        self.text_preprocessor = TextPreprocessor(
            text_col="content", max_vocab=self.max_vocab, min_freq=self.min_freq, maxlen=self.maxlen, n_cpus=1
        )

    def train_data_split(self):
        """
        切分训练集和验证集
        :return:
        """
        # 切分训练集和验证集
        self.labels = self.data.label.values,
        # 生成训练集
        X_text_tr = self.text_preprocessor.fit_transform(self.data)

        return X_text_tr


    def model_build(self):
        """
        构建模型
        :return:
        """
        # 默认的每批次训练数据
        basic_rnn = BasicRNN(
            vocab_size = len(self.text_preprocessor.vocab.itos),
            embed_dim  = self.embed_dim,
            hidden_dim = self.hidden_dim,
            n_layers   = self.n_layers,
            rnn_dropout= self.rnn_dropout,
            head_hidden_dims=[256, 128, 64],
        )
        # 设置模型
        return WideDeep(deep_text=basic_rnn, pred_dim=6)

    async def train(self, task_id:int=None):
        """
        训练数据
        :return:
        """
        # 获取切分数据集
        X_text_tr = self.train_data_split()
        # 设置模型参数
        self.trainer = Trainer(
            self.model_build(),
            objective="multiclass",
            metrics=[Accuracy, F1Score(average=True)]
        )
        # 训练数据
        await self.trainer.fit(
            x_text=X_text_tr,
            target=self.labels[0],
            n_epochs=self.n_epochs,
            batch_size=self.batch_size,
            task_id = task_id
        )

        stoi = self.text_preprocessor.vocab.stoi

        self.tokenizer_json = {
            "vocab": stoi
        }

    def save_model(self, model_path:str=None, model_name:str='wd_model.pt'):
        """
        保存训练好的模型
        :param model_path: 模型保存路径
        :param model_name: 模型保存名称
        :return:
        """
        if not model_path:
            model_path = os.path.join(os.path.abspath(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))), "model", get_standardized_time("%Y%m%d%H%M%S"))
        try:
            os.makedirs(model_path)
        except FileExistsError:
            pass

        with open(os.path.join(model_path,"tokenizer.json"), 'w', encoding='utf-8') as f:
            json.dump(self.tokenizer_json, f, ensure_ascii=False)
        f.close()

        # 生成模型
        self.trainer.save(path=model_path, model_filename=model_name)
        return model_path,model_name