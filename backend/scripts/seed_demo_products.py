"""Insert a small demo catalog for local demos. Idempotent by product name + workspace."""

from sqlalchemy import select

from app.core.database import SessionLocal, engine
from app.models import Product

WORKSPACE = "default"

DEMO_PRODUCTS = [
    {
        "name": "星光降噪蓝牙耳机",
        "description": "入耳式主动降噪，续航约 28 小时，支持多设备切换，适合通勤与开会。包装含充电盒与 Type-C 线。",
        "price_cents": 19900,
        "stock": 50,
        "category": "数码配件",
    },
    {
        "name": "云感记忆棉颈椎枕",
        "description": "慢回弹记忆棉，可拆洗外套，适合侧睡与仰睡。尺寸约 60×40cm，填充物不含乳胶。",
        "price_cents": 12900,
        "stock": 80,
        "category": "家居生活",
    },
    {
        "name": "晴雨两用自动伞",
        "description": "一键开合，防泼水面料，伞骨加固。伞面直径约 105cm，适合日常通勤。",
        "price_cents": 5900,
        "stock": 120,
        "category": "户外出行",
    },
    {
        "name": "便携手持风扇 Pro",
        "description": "三档风速，Type-C 充电，续航约 8 小时。重量约 180g，夏季户外可用。",
        "price_cents": 8900,
        "stock": 0,
        "category": "数码配件",
    },
    {
        "name": "不锈钢保温杯 500ml",
        "description": "真空保温约 6 小时，杯盖可锁止防漏。内壁食品级不锈钢，可放包内携带。",
        "price_cents": 7900,
        "stock": 60,
        "category": "家居生活",
    },
    {
        "name": "机械键盘青轴套装",
        "description": "87 键紧凑布局，热插拔轴体，附键帽拔键器。支持有线连接，适合办公与轻度游戏。",
        "price_cents": 29900,
        "stock": 25,
        "category": "电脑外设",
    },
]


def main() -> int:
    created = 0
    skipped = 0
    with SessionLocal() as session:
        for item in DEMO_PRODUCTS:
            exists = session.scalar(
                select(Product).where(
                    Product.workspace_id == WORKSPACE,
                    Product.name == item["name"],
                )
            )
            if exists:
                skipped += 1
                continue
            session.add(
                Product(
                    workspace_id=WORKSPACE,
                    name=item["name"],
                    description=item["description"],
                    image="",
                    price_cents=item["price_cents"],
                    stock=item["stock"],
                    category=item["category"],
                    active=True,
                )
            )
            created += 1
        session.commit()
        total = len(session.scalars(select(Product).where(Product.workspace_id == WORKSPACE)).all())
    engine.dispose()
    print(f"Demo catalog ready: created={created}, skipped={skipped}, total_in_workspace={total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
