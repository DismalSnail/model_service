import asyncio
import json
import os.path

import numpy as np
import torch
import torch.nn as nn

import pandas as pd
from pandas import DataFrame

from src.model_factory.loader.data_split import Vocab
from src.model_factory.preprocessing.text_preprocessor import TextPreprocessor
from src.model_factory.trainer.metrics import Accuracy, F1Score
from src.model_factory.trainer.trainer import Trainer
from src.model_service.config.constant import CommonConstant
from src.model_service.dao.tb_vista_model_task_dao import TbVistaModelTaskDao
from src.model_service.dao.tb_vista_train_data_dao import TbVistaTrainDataDao
from src.model_service.entity.do.tb_vista_model_task_do import TbVistaModelTaskDo
from src.model_service.entity.vo.common_vo import CrudResponseModel
from src.model_service.exceptions.exception import ServiceException
from src.model_service.service.model_trainer import ModelTrainer
from src.model_service.utils.time_format_util import get_standardized_time
from src.model_service.entity.vo.tb_vista_model_task_vo import TbVistaModelTaskModel, VistaModelTaskPageQueryModel

from sqlalchemy.ext.asyncio import AsyncSession

from src.model_service.config.database import AsyncSessionLocal

from fastapi import Request, UploadFile

# 模型映射
_default_model_map = {

}

_default_processing_map = {

}


def add_model(task_id:int, model:nn.Module):
    """
    添加模型
    :param task_id:
    :param model:
    :return:
    """
    _default_model_map[task_id] = model

def add_processing(task_id:int, textPreprocessor:TextPreprocessor):
    """
    添加模型
    :param task_id:
    :param model:
    :return:
    """
    _default_processing_map[task_id] = textPreprocessor


def read_json_file(file_path):
    data = None
    if os.path.exists(file_path):
        """直接读取JSON文件内容"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        f.close()

    return data


def find_max_value(json_obj):
    if isinstance(json_obj, dict):
        return max(find_max_value(v) for v in json_obj.values())
    elif isinstance(json_obj, list):
        return max(find_max_value(item) for item in json_obj)
    elif isinstance(json_obj, (int, float)):
        return json_obj
    else:
        return float('-inf')

def convert_to_dataframe(data_list)->DataFrame:
    """
    数据转化成可用的DataFrame对象
    :param data_list:
    :return:
    """

    data_arr = []
    for row in data_list:
        data_arr.append({
            "content": row
        })
    #
    return pd.DataFrame(data_arr)

class ModelTaskService:
    """
    通用模块服务层
    """

    @classmethod
    async def add_model_task_services(cls, query_db: AsyncSession, page_object: TbVistaModelTaskModel):
        """
        新增模型任务信息service

        :param query_db: orm对象
        :param page_object: 新增模型任务信息
        :return: 新增模型任务信息校验结果
        """

        if not await cls.check_model_name_unique_services(query_db, page_object.id):
            raise ServiceException(message=f'新增模型任务{page_object.task_name}失败，模型任务已存在')
        try:
            await TbVistaModelTaskDao.add_model_task_dao(query_db, page_object)
            await query_db.commit()
            return CrudResponseModel(is_success=True, message='新增成功')
        except Exception as e:
            await query_db.rollback()
            raise e

    @classmethod
    async def get_model_task_list(cls, query_db: AsyncSession, query_object: VistaModelTaskPageQueryModel, is_page: bool = False):
        """
        获取模型任务列表
        :param query_db:
        :param query_object:
        :param is_page:
        :return:
        """

        try:
            model_task_list = await TbVistaModelTaskDao.get_model_task_list(db=query_db, query_object=query_object, is_page=True)
            await query_db.commit()
            return CrudResponseModel(is_success=True, message='获取模型任务列表成功', result={"data": model_task_list})
        except Exception as e:
            await query_db.rollback()
            raise e

    @classmethod
    async def deploy_model(cls, query_db: AsyncSession, task_id: int):
        """
        部署模型
        :param query_db:
        :param task_id:
        :return:
        """

        try:
            # 获取模型任务
            model_task = await TbVistaModelTaskDao.get_model_task_by_id(db=query_db,id=task_id)
            model_path = model_task.model_path
            # 获取模型
            model = torch.load(model_path, weights_only=False)
            # 添加模型
            add_model(task_id=task_id, model=model)
            return CrudResponseModel(is_success=True, message='部署模型成功', result={"data": model_task.task_name})
        except Exception as e:
            await query_db.rollback()
            raise e

    @classmethod
    async def data_predict(cls, query_db: AsyncSession, data_list:list[str], task_id: int):
        """
        数据预测
        :param query_db:
        :param data_list:
        :param task_id:
        :return:
        """

        try:
            # 获取模型任务
            model_task = await TbVistaModelTaskDao.get_model_task_by_id(db=query_db, id=task_id)
            model_path = model_task.model_path
            model_name = model_task.model_name
            # 加载模型
            predict_model = torch.load(os.path.join(model_path,model_name), weights_only=False)
            # 判断任务是否已缓存
            if task_id in _default_processing_map:
                text_preprocessor = _default_processing_map.get(task_id)
            else:
                # 获取分词配置
                tokenizer_json = read_json_file(os.path.join(model_path, "tokenizer.json"))
                # 定义文本预处理器
                text_preprocessor = TextPreprocessor(
                    text_col="content", max_vocab=30000, min_freq=2, maxlen=120, n_cpus=1
                )
                # 设置分词集
                vocab: Vocab = Vocab(
                    max_vocab=3000,
                    min_freq=2,
                    pad_idx=1,
                )
                vocab.set_stoi(tokenizer_json['vocab'])
                # 设置词属性
                text_preprocessor.vocab = vocab
                # 添加到对象映射
                add_processing(task_id=task_id, textPreprocessor=text_preprocessor)

            # 生成DataFrame对象
            df: DataFrame = convert_to_dataframe(data_list)
            # 获取embedding数组
            test_data = text_preprocessor.transform(df)
            # 创建Trainer对象
            trainer = Trainer(
                model = predict_model,
                objective="multiclass",
                metrics=[Accuracy, F1Score(average=True)]
            )
            preds_text = trainer.predict_proba(x_text=test_data, batch_size=32)

            print(str(preds_text.max()))

            pred_text_class = np.argmax(preds_text)

            return CrudResponseModel(is_success=True, message='数据预测成功', result=pred_text_class.item())
        except Exception as e:
            await query_db.rollback()
            raise e

    @classmethod
    async def add_or_update_model_task_services(cls, query_db: AsyncSession, model_task: TbVistaModelTaskModel):
        """
        新增模型任务信息service

        :param query_db: orm对象
        :param model_task: 新增模型任务信息
        :return: 新增模型任务信息校验结果
        """

        try:
            await TbVistaModelTaskDao.add_or_update_model_task_dao(query_db, model_task)
            await query_db.commit()
            return CrudResponseModel(is_success=True, message='新增或编辑成功')
        except Exception as e:
            await query_db.rollback()
            raise e

    @classmethod
    async def get_task_processing(cls, query_db: AsyncSession, task_id: int):
        """
        获取模型任务进度

        :param query_db: orm对象
        :param task_id: 模型任务ID
        :return: 获取模型任务进度
        """

        try:
            task_processing = await TbVistaModelTaskDao.get_task_processing(query_db, task_id)
            await query_db.commit()
            return CrudResponseModel(is_success=True, message='获取模型任务进度成功', result={'task_processing':task_processing})
        except Exception as e:
            await query_db.rollback()
            raise e

    @classmethod
    async def task_running(cls, task_id: int, data_id: int):
        """
        运行模型任务（输入任务ID，获取训练集，训练完成后输出模型，并更改任务状态）

        :param query_db: orm对象
        :param task_id: 模型任务ID
        :param data_id: 训练集ID
        :return: 获取模型任务进度
        """
        async with AsyncSessionLocal() as query_db:
            # 开始时间
            start_time = get_standardized_time()
            try:
                # 模型任务
                model_task:TbVistaModelTaskDo = await (TbVistaModelTaskDao.get_model_task_by_id(db=query_db, id=task_id))
                # 转化成字典
                param:dict = dict() if not model_task.model_param else json.loads(model_task.model_param)
                # 加载数据
                data:DataFrame = await TbVistaTrainDataDao.get_dataframe(db=query_db, data_id=data_id)
                # 模型训练类
                model_trainer = ModelTrainer(data=data, param=param)
                await model_trainer.train(task_id=task_id)
                # 保存模型(返回模型路径)
                model_path,model_name = model_trainer.save_model()
                # 结束时间
                end_time = get_standardized_time()
                # 生成模型
                await TbVistaModelTaskDao.update_model_task_status(db = query_db, task_id = task_id, running_status = "1", start_time=start_time, end_time=end_time, model_path = model_path, model_name=model_name)
                # 提交更新SQL
                await query_db.commit()
            except Exception as e:
                await query_db.rollback()
                raise e
            finally:
                await query_db.close()

    @classmethod
    async def del_model_task_services(cls, query_db: AsyncSession, task_id: int):
        """
        新增模型任务信息service

        :param query_db: orm对象
        :param task_id: 新增模型任务信息
        :return: 新增模型任务信息校验结果
        """

        if not await cls.check_model_name_unique_services(query_db, task_id):
            raise ServiceException(message=f'增模型任务{task_id}不存在....')
        try:
            await TbVistaModelTaskDao.del_model_task_dao(query_db, task_id)
            await query_db.commit()
            return CrudResponseModel(is_success=True, message='删除成功')
        except Exception as e:
            await query_db.rollback()
            raise e

    @classmethod
    async def upload_train_data(cls, request: Request, label_mapping: dict, file: UploadFile, db: AsyncSession):
        """
        上传训练数据集

        :param request:
        :param label_mapping
        :param file:
        :param db
        :return:
        """

        try:
            await TbVistaTrainDataDao.upload_train_data(db=db, request=request, label_mapping =label_mapping, file=file)
            return CrudResponseModel(is_success=True, message='上传成功')
        except Exception as e:
            raise e

    @classmethod
    async def check_model_name_unique_services(cls, query_db: AsyncSession, id: int):
        """
        校验模型任务是否唯一service

        :param query_db: orm对象
        :param page_object: 部门对象
        :return: 校验结果
        """
        model_task = await TbVistaModelTaskDao.get_model_task_by_id(
            query_db, id
        )
        if model_task:
            return CommonConstant.NOT_UNIQUE

if __name__ == '__main__':
    result = []
    n = 5  # 假设我们想要的数组长度是5

    tokenizer_json = read_json_file(os.path.join("D:\\workspace\\model_engine\\model\\20251218170436", "tokenizer.json"))
    default_value = None  # 默认值
    n = len(tokenizer_json['vocab'])
    result = [default_value for _ in range(n)]
    d = find_max_value(tokenizer_json['vocab'])
    for key in tokenizer_json['vocab']:
        print(key)
        index = tokenizer_json['vocab'][key]
        result[index] = key