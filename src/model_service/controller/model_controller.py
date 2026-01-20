
import asyncio
import json

from src.model_service.config.get_db import get_db
from src.model_service.utils.log_util import logger
from src.model_service.config.enums import BusinessType
from src.model_service.annotation.log_annotation import Log
from src.model_service.utils.response_util import ResponseUtil
from src.model_service.service.model_task_service import ModelTaskService
from src.model_service.entity.vo.tb_vista_model_task_vo import TbVistaModelTaskModel, VistaModelTaskPageQueryModel


from sqlalchemy.ext.asyncio import AsyncSession

from fastapi import Depends
from fastapi import APIRouter, File, Request, UploadFile

modelController = APIRouter(prefix='/model')


# 新增模型任务
@modelController.post('/add')
@Log(title='新增模型任务', business_type=BusinessType.INSERT)
async def add_model_task(
    request: Request,
    model_task: TbVistaModelTaskModel,
    query_db: AsyncSession = Depends(get_db)
):
    add_model_task_result = await ModelTaskService.add_model_task_services(query_db, model_task)
    logger.info(add_model_task_result.message)

    return ResponseUtil.success(data=add_model_task_result)


# 删除模型任务
@modelController.post('/del')
@Log(title='删除模型任务', business_type=BusinessType.DELETE)
async def del_model_task(
    request: Request,
    task_id: int,
    query_db: AsyncSession = Depends(get_db)
):
    del_model_task_result = await ModelTaskService.del_model_task_services(query_db, task_id)
    logger.info(del_model_task_result.message)

    return ResponseUtil.success(data=del_model_task_result)


# 修改模型任务
@modelController.post('/addOrUpdate')
@Log(title='新增或修改模型任务', business_type=BusinessType.DELETE)
async def add_or_update_model_task(
    request: Request,
    model_task: TbVistaModelTaskModel,
    query_db: AsyncSession = Depends(get_db)
):
    add_model_task_result = await ModelTaskService.add_or_update_model_task_services(query_db, model_task)
    logger.info(add_model_task_result.message)

    return ResponseUtil.success(data=add_model_task_result)


# 任务状态获取
@modelController.get('/get_task_processing')
@Log(title='任务状态获取', business_type=BusinessType.OTHER)
async def get_task_processing(
    request: Request,
    task_id: int,
    query_db: AsyncSession = Depends(get_db)
):
    task_processing_result = await ModelTaskService.get_task_processing(query_db, task_id)
    logger.info(task_processing_result.message)
    return ResponseUtil.success(data=task_processing_result.result)


# 模型任务运行
@modelController.get('/task/running')
async def running_task(
    request: Request,
    task_id: int,
    data_id: int,
):
    # 异步处理
    asyncio.create_task(ModelTaskService.task_running(task_id=task_id, data_id=data_id))
    logger.info("已触发模型训练任务,任务ID:{}-数据ID:{}".format(str(task_id), str(data_id)))
    return ResponseUtil.success(data={})


# 模型任务列表
@modelController.post('/list')
@Log(title='模型任务列表', business_type=BusinessType.OTHER)
async def list_model_task(
    request: Request,
    model_task: VistaModelTaskPageQueryModel,
    query_db: AsyncSession = Depends(get_db)
):
    model_task_list = await ModelTaskService.get_model_task_list(query_db, model_task)
    logger.info(model_task_list.message)

    return ResponseUtil.success(data=model_task_list.result['data'].rows,page_size=model_task.page_size,page_num=model_task.page_num,total_count=model_task_list.result['data'].total)


# 上传训练数据集
@modelController.post('/upload')
@Log(title='上传训练数据集', business_type=BusinessType.OTHER)
async def upload_train_data(
        request: Request,
        label_mapping: str,
        file: UploadFile = File(...),
        query_db: AsyncSession = Depends(get_db)):
    label_mapping = label_mapping if not label_mapping else json.loads(label_mapping)
    upload_result = await ModelTaskService.upload_train_data(request=request, label_mapping= label_mapping, file=file, db=query_db)
    logger.info('上传训练数据集成功')

    return ResponseUtil.success(model_content=upload_result.result)


# 模型部署
@modelController.post('/deploy')
@Log(title='模型部署', business_type=BusinessType.UPDATE)
async def deploy_model(
    request: Request,
    task_id: int,
    query_db: AsyncSession = Depends(get_db)
):
    model_deploy = await ModelTaskService.deploy_model(query_db, task_id)
    logger.info(model_deploy.message)

    return ResponseUtil.success(data={})


# 模型推荐接口
@modelController.post('/predict')
# @Log(title='模型部署', business_type=BusinessType.OTHER)
async def data_predict(
    request: Request,
    task_id: int,
    data_list: list[str] = list(),
    query_db: AsyncSession = Depends(get_db)
):
    predict_result = await ModelTaskService.data_predict(query_db, data_list, task_id)
    logger.info(predict_result.message)

    return ResponseUtil.success(data=predict_result.result)
