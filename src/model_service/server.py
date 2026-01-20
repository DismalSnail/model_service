from contextlib import asynccontextmanager
from fastapi import FastAPI
from config.env import AppConfig
from config.get_db import init_create_table,load_all_model
from exceptions.handle import handle_exception
from src.model_service.config.cors_middleware import add_cors_middleware
from src.model_service.config.staticfiles import mount_staticfiles
from src.model_service.controller.common_controller import commonController
from src.model_service.controller.model_controller import modelController
from src.model_service.controller.server_controller import serverController
from utils.common_util import worship
from utils.log_util import logger


# 生命周期事件
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f'{AppConfig.app_name}开始启动')
    worship()
    await init_create_table()
    await load_all_model()
    # app.state.redis = await RedisUtil.create_redis_pool()
    # await RedisUtil.init_sys_dict(app.state.redis)
    # await RedisUtil.init_sys_config(app.state.redis)
    logger.info(f'{AppConfig.app_name}启动成功')
    yield
    # await RedisUtil.close_redis_pool(app)


# 初始化FastAPI对象
app = FastAPI(
    title=AppConfig.app_name,
    description=f'{AppConfig.app_name}接口文档',
    version=AppConfig.app_version,
    lifespan=lifespan,
)

# 挂载子应用
mount_staticfiles(app)
# 加载跨域处理方法
add_cors_middleware(app)
# 加载全局异常处理方法
handle_exception(app)


# 加载路由列表
controller_list = [
    {'router': serverController, 'tags': ['系统监控-菜单管理']},
    {'router': modelController, 'tags': ['模型管理模块']},
    {'router': commonController, 'tags': ['通用模块']}
]

for controller in controller_list:
    app.include_router(router=controller.get('router'), tags=controller.get('tags'))
