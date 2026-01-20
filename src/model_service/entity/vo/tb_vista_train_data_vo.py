
from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field

from typing import Optional


class TbVistaTrainDataModel(BaseModel):
    """
    参数配置表对应pydantic模型
    """

    model_config = ConfigDict(from_attributes=True)

    id: Optional[int] = Field(default=None, description='参数主键')
    data_id: Optional[int] = Field(default=None, description='数据集ID')
    content: Optional[str] = Field(default=None, description='内容')
    label_code: Optional[int] = Field(default=None, description='标注结果标签值')
    label_name: Optional[str] = Field(default=None, description='标注结果标签名称')
    is_train: Optional[str] = Field(default=None, description='是否已训练')
    create_time: Optional[datetime] = Field(default=None, description='创建时间')
    update_time: Optional[datetime] = Field(default=None, description='更新时间')


class VistaTrainDataQuery(TbVistaTrainDataModel):
    """
    参数配置管理不分页查询模型
    """

    begin_time_str: Optional[str] = Field(default=None, description='开始时间')
    end_time_str: Optional[str] = Field(default=None, description='结束时间')


class VistaTrainDataPageQueryModel(VistaTrainDataQuery):
    """
    参数配置管理分页查询模型
    """

    page_num: int = Field(default=1, description='当前页码')
    page_size: int = Field(default=10, description='每页记录数')


class VistaTrainDataMapping(BaseModel):
    """
    训练数据字典映射
    """
    label: str =  Field(default=None, description='标签名称')
    code:  int =  Field(default=None, description='标签编码')

