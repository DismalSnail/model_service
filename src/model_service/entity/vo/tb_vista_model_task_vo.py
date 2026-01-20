
from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field

from typing import Optional


class TbVistaModelTaskModel(BaseModel):
    """
    参数配置表对应pydantic模型
    """

    model_config = ConfigDict(from_attributes=True)

    id: Optional[int] = Field(default=None, description='参数主键')
    model_type: Optional[str] = Field(default=None, description='显示类型')
    model_name: Optional[str] = Field(default=None, description='模型名称')
    task_name: Optional[str] = Field(default=None, description='任务名称')
    model_status: Optional[str] = Field(default=None, description='-1 未启动 0 运行中 1 已完成 2 启动失败')
    model_processing: Optional[str] = Field(default=None, description='模型进度')
    model_param: Optional[str] = Field(default=None, description='模型参数')
    model_path: Optional[str] = Field(default=None, description='模型路径')
    gpu_core: Optional[int] = Field(default=None, description='系统内置（Y是 N否）')
    start_time: Optional[datetime] = Field(default=None, description='训练结束时间')
    end_time: Optional[datetime] = Field(default=None, description='训练结束时间')
    create_by: Optional[str] = Field(default=None, description='创建者')
    create_time: Optional[datetime] = Field(default=None, description='创建时间')
    update_by: Optional[str] = Field(default=None, description='更新者')
    update_time: Optional[datetime] = Field(default=None, description='更新时间')


class VistaModelTaskQuery(TbVistaModelTaskModel):
    """
    参数配置管理不分页查询模型
    """

    begin_time_str: Optional[str] = Field(default=None, description='开始时间')
    end_time_str: Optional[str] = Field(default=None, description='结束时间')


class VistaModelTaskPageQueryModel(VistaModelTaskQuery):
    """
    参数配置管理分页查询模型
    """

    page_num: int = Field(default=1, description='当前页码')
    page_size: int = Field(default=10, description='每页记录数')


class DeleteConfigModel(BaseModel):
    """
    删除参数配置模型
    """

    id: str = Field(description='需要删除的参数主键')
