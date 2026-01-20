from fastapi import APIRouter, Depends, Request

from src.model_service.entity.vo.server_vo import ServerMonitorModel
from src.model_service.service.server_service import ServerService
from src.model_service.utils.response_util import ResponseUtil
from src.model_service.utils.log_util import logger


serverController = APIRouter(prefix='/monitor/server')


@serverController.get(
    '', response_model=ServerMonitorModel
)
async def get_monitor_server_info(request: Request):
    # 获取全量数据
    server_info_query_result = await ServerService.get_server_monitor_info()
    logger.info('获取成功')

    return ResponseUtil.success(data=server_info_query_result)
