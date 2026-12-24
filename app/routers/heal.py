from fastapi import APIRouter
from app.schemas.models import HealRequest, HealResponse
from app.modules.healer import GuardianHealer

router = APIRouter(prefix="/api/v1/guardian", tags=["healing"])

@router.post(
    "/heal",
    response_model=HealResponse,
    summary="Experimental Repair Review",
    description="Returns an experimental code-classification review signal. This endpoint does not generate a validated patch, modify a repository, run tests, or create a pull request."
)
async def auto_heal(req: HealRequest):
    return await GuardianHealer.heal(req)
