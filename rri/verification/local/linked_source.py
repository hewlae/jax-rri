"""Generate bounded Fortran observers at verified RRI source locations."""
from .coupling_exchange import EXCHANGE_OBSERVATIONS
from .coupling_support import instrument


EXCHANGE = """module exchange_trace
integer flags(4),exchange_unit
logical exchange_active
end module
"""

EVENTS = """module slope_event_record
implicit none
contains
subroutine slope_before(unit, step, time, dt, frame, error)
 integer, value :: unit, step, frame
 real(8), value :: time, dt, error
 write(unit) step,time,dt,frame,error
end subroutine
subroutine slope_after(unit, reject, dt, time)
 integer, value :: unit, reject
 real(8), value :: dt,time
 write(unit) reject,dt,time
end subroutine
end module
"""

END_OPEN = """open(newunit=outer_end, file='outer-end.bin', access='stream', form='unformatted', status='replace')
"""

RAIN_TABLE = """open(newunit=rain_table,file='native-rain-table.bin',access='stream',form='unformatted',status='replace')
write(rain_table) tt_max_rain,ny_rain,nx_rain,ny,nx
write(rain_table) t_rain,rain_i,rain_j,qp
close(rain_table)
"""


def endpoint(step):
    return f""" if(t .eq. {step}) then
  write(outer_end) time, sout, hr_idx, hs_idx, gampt_ff_idx, qr_ave_idx
  close(outer_end)
  stop
 endif
"""


def quiet_lines(step):
    return {67: "integer outer_end\n", 598: END_OPEN, 991: endpoint(step)}


def phase_lines(step, storage_calculation):
    return {
        9: "use exchange_trace, only: exchange_unit, exchange_active\n",
        67: "integer outer_end\ninteger outer_state, outer_rk, outer_k\n",
        68: "integer slope_trace, soil_trace, geom_trace, start_trace, slope_next, budget_log, drain_log\n",
        598: """open(newunit=budget_log,file='budget.bin',access='stream',form='unformatted',status='replace')
open(newunit=drain_log,file='drain.bin',access='stream',form='unformatted',status='replace')
""" + END_OPEN + """open(newunit=outer_state, file='outer-state.bin', access='stream', form='unformatted', status='replace')
open(newunit=outer_rk, file='outer-rk.bin', access='stream', form='unformatted', status='replace')
write(outer_state) riv_count, slo_count, area, eps, ddt_min_riv
write(outer_state) riv_idx2i, riv_idx2j, slo_idx2i, slo_idx2j, area_ratio_idx
open(newunit=exchange_unit,file='basin-exchange.bin',access='stream',form='unformatted',status='replace')
open(newunit=slope_next,file='slope-next.bin', &
 access='stream',form='unformatted',status='replace')
open(newunit=slope_trace,file='basin-slope.bin',access='stream',form='unformatted',status='replace')
open(newunit=soil_trace,file='basin-soil.bin',access='stream',form='unformatted',status='replace')
open(newunit=start_trace,file='basin-start.bin',access='stream',form='unformatted',status='replace')
open(newunit=geom_trace,file='basin-geometry.bin',access='stream',form='unformatted',status='replace')
write(geom_trace) down_riv_idx, domain_riv_idx, domain_slo_idx
write(geom_trace) zb_riv_idx, len_riv_idx, depth_idx, height_idx, width_idx, dis_riv_idx
close(geom_trace)
""",
        599: """ exchange_active = t >= 1
 if(t == 1) then
  write(start_trace) rain_sum,sout,(gampt_ff(slo_idx2i(k),slo_idx2j(k)),k=1,slo_count)
  close(start_trace)
 endif
""",
        621: " if(t >= 1) write(outer_state) t, hr_idx, (hs(slo_idx2i(outer_k), slo_idx2j(outer_k)), outer_k=1,slo_count)\n",
        625: " if(t >= 1) write(outer_state) vr_idx\n",
        645: "  if(t >= 1) write(outer_rk) t, time, ddt\n",
        **dict.fromkeys((650, 656, 662, 668, 674, 680), "  if(t >= 1) write(outer_rk) qr_idx, vr_temp\n"),
        691: "  if(t >= 1) write(outer_rk) errmax, vr_temp\n",
        700: "   if(t >= 1) write(outer_rk) 1, ddt, time, qr_ave_temp_idx\n",
        712: "   if(t >= 1) write(outer_rk) 0, ddt, time, qr_ave_temp_idx\n",
        721: " if(t >= 1) write(outer_state) vr_idx, hr_idx, qr_ave_idx\n",
        961: " if(t >= 1) write(outer_state) hs_idx\n",
        964: """ if(t >= 1) write(outer_state) hr_idx, hs_idx
 if(t >= 1) write(outer_state) (qrs(riv_idx2i(outer_k), riv_idx2j(outer_k)), outer_k=1,riv_count)
""",
        967: """ if(t >= 1) write(soil_trace) rain_sum,gampt_ff_idx,gampt_f_idx
 if(t >= 1) write(outer_state) hs_idx
""",
        975: "    write(drain_log) t,i,j,1,hs(i,j)*area\n",
        979: "     write(drain_log) t,i,j,2,vr_out\n",
        991: f""" if(t >= 1) write(outer_state) hr_idx, hs_idx, sout
 {storage_calculation}
 write(budget_log) rain_sum,sout,ss+sr+si+sg,rain_sum-aevp_sum-sout-(ss+sr+si+sg)+sinit,ss,sr,si
 if(t .eq. {step}) then
  close(outer_state)
  close(outer_rk)
 endif
""" + endpoint(step),
    }


def prepare_sources(root, source):
    original = source / "RRI.f90"
    storage_calculation = original.read_bytes().splitlines()[493].decode("ascii").strip()
    first = phase_lines(1, storage_calculation)
    first[9] = "use slope_event_record\n" + first[9]
    first[68] = first[68].rstrip() + ", rain_table\n"
    first[598] += RAIN_TABLE
    first[821] = "  if(t == 1) call slope_before(slope_trace,t,time,ddt,itemp,errmax)\n"
    first[830] = "   if(t == 1) call slope_after(slope_next,1,ddt,time)\n"
    first[837] = "   if(t == 1) call slope_after(slope_next,0,ddt,time)\n"
    for name, lines in (("quiet", quiet_lines(2)), ("quiet-prefix", quiet_lines(1)),
                        ("record", phase_lines(2, storage_calculation)), ("first-window", first)):
        instrument(original, root / f"{name}.f90", lines)
    instrument(source / "RRI_RivSlo.f90", root / "record-exchange.f90", {
        **EXCHANGE_OBSERVATIONS,
        25: "  flags = 0\n",
        176: "  if(exchange_active) write(exchange_unit) riv_ij2idx(i,j),flags\n",
    })
    (root / "exchange-trace.f90").write_text(EXCHANGE)
    (root / "slope-events.f90").write_text(EVENTS)
