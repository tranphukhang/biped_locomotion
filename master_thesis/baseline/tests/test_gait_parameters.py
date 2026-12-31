"""Run: python -m master_thesis.baseline.tests.test_gait_parameters"""
from dataclasses import replace
import torch
from ..config import BaselineConfig
from ..gait_parameters import GaitParameterTable, PARAMETER_FIELDS
from ..velocity_command import VelocityCommand
from ..planner.contact_scheduler import ContactScheduler
from ..planner.motion_planner import MotionPlanner

HOME = [[0., .065, 0.], [0., -.065, 0.]]
TARGETS = [[.04,0.,0.],[-.04,0.,0.],[0.,.04,0.],[0.,-.04,0.],[0.,0.,.6],[0.,0.,-.6]]

def check(x,y):
    torch.testing.assert_close(x,y,rtol=1e-9,atol=1e-9)

def config_with_validation_bounds():
    # Unit-test fixtures ONLY. Production residual limits are all zero.
    bounds = (((-.2,.5),(-.001,.002),(-1,1),(-1,1)),)*4 + (
             ((0.,0.),(-.002,.002),(-1,1),(-1,1)),)*2
    return replace(BaselineConfig(), gait_delta_bounds=bounds,
                   gait_allowed_timing_pairs=(((11,3),(12,4)),)+ ((),)*5)

def test_profiles_and_decoding():
    cfg = BaselineConfig();table=GaitParameterTable(cfg)
    target=torch.tensor(TARGETS,dtype=cfg.dtype);previous=torch.full((6,),6)
    p=table.propose(target,previous)
    check(p['step_ticks'],torch.tensor([11,12,12,10,11,11]))
    check(p['dsp_ticks'],torch.tensor([3,4,4,3,3,3]))
    check(p['landing_gain'],torch.tensor([2.,2.,1.5,1.5,1.,1.],dtype=cfg.dtype))
    check(p['swing_height_target'],torch.tensor([.01,.0125,.0125,.01,.0125,.01],dtype=cfg.dtype))
    # Production bounds disable every residual before an admissible range is selected.
    for k in PARAMETER_FIELDS:
        check(table.propose(target,previous,torch.ones((6,4)))[k],p[k])
    table=GaitParameterTable(config_with_validation_bounds())
    a=torch.tensor([[1.,.5,1.,1.]]*6,dtype=cfg.dtype)
    r=table.propose(target,previous,a)
    assert (r['step_ticks'][0].item(),r['dsp_ticks'][0].item())==(12,4)
    check(r['landing_gain'][0],torch.tensor(2.5,dtype=cfg.dtype))
    check(r['swing_height_target'][0],torch.tensor(.011,dtype=cfg.dtype))
    check(r['first_swing_height_target'][0],torch.tensor(.013,dtype=cfg.dtype))
    # Nearest allowed pair, not independently clamped invalid dimensions.
    a[0,2:]=torch.tensor([-1.,1.])
    r=table.propose(target,previous,a)
    assert (r['step_ticks'][0].item(),r['dsp_ticks'][0].item())==(11,3)
    assert torch.all(r['step_ticks']>r['dsp_ticks'])
    check(r['landing_gain'][4:],torch.ones(2,dtype=cfg.dtype))
    neg=table.propose(target,previous,-torch.ones((6,4)))
    check(neg['landing_gain'][0],torch.tensor(1.8,dtype=cfg.dtype))
    check(neg['swing_height_target'][0],torch.tensor(.009,dtype=cfg.dtype))
    print('PASS: six profiles, asymmetric residual scaling, integer and allowed timing-pair projection')

def test_landing_gain():
    cfg=BaselineConfig()
    profiles=list(cfg.gait_profiles);profiles[0]=(1.,*profiles[0][1:])
    cfg1=replace(cfg,gait_profiles=tuple(profiles))
    c0=VelocityCommand(cfg,1);c1=VelocityCommand(cfg1,1)
    p0=MotionPlanner(cfg,HOME,1);p1=MotionPlanner(cfg1,HOME,1)
    target=torch.tensor([TARGETS[0]],dtype=cfg.dtype)
    c0.set_target(target);c1.set_target(target)
    r0=p0.update(c0,30);r1=p1.update(c1,30)
    # The only nominal difference is the landing displacement.
    check(r0['center_xy_preview'],r1['center_xy_preview'])
    check(r0['velocity_xy_preview'],r1['velocity_xy_preview'])
    n=r0['phase']['step_ticks']
    end,_=p0.footstep.integrate_command(p0.center_xy,p0.yaw,c0.preview(int(n.max())),n)
    check(r0['landing']['p_land_nom'][:,:2]-r1['landing']['p_land_nom'][:,:2],end-p0.center_xy)
    assert (r0['zmp_preview']-r1['zmp_preview']).abs().max()>0
    print('PASS: K affects nominal landing and ZMP only, not command or center integration')

def test_latching_and_transition():
    cfg=config_with_validation_bounds()
    target=torch.tensor(TARGETS,dtype=cfg.dtype)
    cmd=VelocityCommand(cfg,6);planner=MotionPlanner(cfg,HOME,6)
    assert not planner.scheduler.gait_update_due(torch.zeros_like(target)).any()
    assert planner.scheduler.gait_update_due(target).all()
    before=None
    for tick in range(100):
        t=target.clone()
        # asynchronous change while walking and asymmetric stopping.
        if tick>=5:t[0]=target[2]
        if tick>=16:t[1]=0
        if tick>=45:t[:]=0
        a=torch.ones((6,4),dtype=cfg.dtype) * (1 if tick%2==0 else -1)
        # Expected current parameters never depend on action outside boundary.
        due=planner.scheduler.gait_update_due(t)
        cmd.set_target(t)
        r=planner.update(cmd,30,gait_action=a)
        phase=r['phase']
        assert torch.all(phase['step_ticks']>phase['dsp_ticks'])
        check(phase['ssp_ticks'],phase['step_ticks']-phase['dsp_ticks'])
        active=phase['mode']!=ContactScheduler.STAND
        check(phase['dsp'],active & (phase['local_tick']<phase['dsp_ticks']))
        if before is not None:
            # STOPPING boundary may change to nominal for the closing step.
            unchanged=~due & active & (phase['local_tick']!=0)
            for name in PARAMETER_FIELDS:
                check(phase[name][unchanged],before[name][unchanged])
        if tick==5:assert phase['gait_id'][0].item()==0
        if tick==12:assert phase['gait_id'][0].item()==2
        if tick>=16:assert phase['gait_id'][1].item()==1
        before={key:phase[key].clone() for key in PARAMETER_FIELDS}
        # Current preview always matches the committed fields.
        for name,value in phase.items():check(r['phase_preview'][name][:,0],value)
        planner.advance();cmd.advance()
    final=planner.scheduler.current()
    assert bool((final['mode']==ContactScheduler.STAND).all())
    assert not planner.scheduler.gait_update_due(torch.zeros_like(target)).any()
    # Partial reset returns one environment to old fixed stand state.
    snapshot=planner.scheduler.current();planner.reset([0]);out=planner.scheduler.current()
    for name in PARAMETER_FIELDS:
        check(out[name][1:],snapshot[name][1:])
    print('PASS: independent step-boundary latching, gait changes, stopping, reset and preview tick zero')

def test_preview_held_residuals():
    cfg=config_with_validation_bounds()
    target=torch.tensor(TARGETS,dtype=cfg.dtype);a=torch.ones((6,4),dtype=cfg.dtype)
    cmd=VelocityCommand(cfg,6);planner=MotionPlanner(cfg,HOME,6)
    out=[]
    for k in range(115):
        cmd.set_target(target if k<50 else torch.zeros_like(target))
        out.append(planner.update(cmd,30,gait_action=a))
        planner.advance();cmd.advance()
    for k in (0,4,13,23,50,54,70,76,90):
        end=min(k+31,50 if k<50 else len(out))
        for name,v in out[k]['phase_preview'].items():
            check(v[:,:end-k],torch.stack([r['phase'][name] for r in out[k:end]],dim=1))
        check(out[k]['zmp_preview'][:,:end-k],torch.stack([r['p_zmp_ref'] for r in out[k:end]],dim=1))
    print('PASS: variable-timing vectorized preview equals executed contact/ZMP under held residuals and stop')

def main():
    torch.set_num_threads(1)
    test_profiles_and_decoding();test_landing_gain();test_latching_and_transition();test_preview_held_residuals()
    print('ALL GAIT PARAMETER TESTS PASSED')

if __name__=='__main__':main()
