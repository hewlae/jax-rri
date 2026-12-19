"""Native source instrumentation for the basin diagnostic window."""

from rri.casefiles import sha256_file


_MAIN_SHA256 = "c1471801a5ae88580617228bd121c27650971548b0774ce4984a77f48879cb6c"
_DECLARATIONS = """integer diag_in, diag_geo, diag_log, diag_end, diag_nx, diag_ny, diag_nr, diag_ns
integer diag_mode, diag_completed, diag_k, diag_i, diag_j
character(6) diag_observer
logical diag_record
real(8) diag_dt
real(8), allocatable :: diag_hr(:)
"""
_INITIALIZE = """if (command_argument_count() /= 1) error stop 'Expected basin observer mode'
call get_command_argument(1, diag_observer, status=diag_k)
if (diag_k /= 0) error stop 'Could not read basin observer mode'
select case (diag_observer)
case ('record')
  diag_record = .true.
case ('quiet')
  diag_record = .false.
case default
  error stop 'Invalid basin observer mode'
end select
if (bound_riv_wlev_switch /= 0 .or. bound_riv_disc_switch /= 0 .or. &
    dam_switch /= 0 .or. div_switch /= 0 .or. any(sec_map_idx /= 0)) error stop 'Unsupported diagnostic boundary'
open(newunit=diag_in, file='river-start.bin', access='stream', form='unformatted', status='old')
read(diag_in) diag_nx, diag_ny, diag_nr, diag_ns, diag_completed, diag_mode, diag_dt
if (diag_nx /= nx .or. diag_ny /= ny .or. diag_nr /= riv_count .or. diag_ns /= slo_count) &
  error stop 'Diagnostic grid dimensions differ'
if (diag_completed < 0 .or. diag_completed >= maxt .or. diag_dt <= 0.d0 .or. diag_dt > dble(dt)) &
  error stop 'Invalid diagnostic time'
open(newunit=diag_geo, file='river-geometry.bin', access='stream', form='unformatted', status='new')
write(diag_geo) nx, ny, riv_count, slo_count, dt, dt_riv
write(diag_geo) dx, dy, area, length, ns_river, eps, safety, pshrnk, ddt_min_riv
write(diag_geo) riv_idx2i, riv_idx2j, down_riv_idx, domain_riv_idx, dif_riv_idx, sec_map_idx
write(diag_geo) width_idx, depth_idx, height_idx, len_riv_idx, zb_riv_idx, dis_riv_idx, area_ratio_idx
write(diag_geo) slo_idx2i, slo_idx2j, domain_slo_idx
close(diag_geo)
if (diag_record) then
  allocate(diag_hr(riv_count))
  open(newunit=diag_log, file='river-attempts.bin', access='stream', form='unformatted', status='new')
endif
"""
_LOAD_STATE = """ do diag_k=1,riv_count
  read(diag_in) diag_i, diag_j, vr_idx(diag_k)
  if (diag_i /= riv_idx2i(diag_k) .or. diag_j /= riv_idx2j(diag_k)) error stop 'River cell order differs'
 enddo
 do diag_k=1,slo_count
  read(diag_in) diag_i, diag_j, hs_idx(diag_k), gampt_ff_idx(diag_k)
  if (diag_i /= slo_idx2i(diag_k) .or. diag_j /= slo_idx2j(diag_k)) error stop 'Slope cell order differs'
 enddo
 close(diag_in)
"""
_ENDPOINT = """ open(newunit=diag_end, file='river-end.bin', access='stream', form='unformatted', status='new')
 write(diag_end) time, vr_idx, hr_idx, qr_ave_idx
 close(diag_end)
 stop
"""


def instrument_main(source, target):
    if sha256_file(source) != _MAIN_SHA256:
        raise ValueError("Unexpected RRI.f90 SHA-256")
    edits = {
        67: _DECLARATIONS,
        598: _INITIALIZE + "do t = diag_completed + 1, diag_completed + 1\n",
        610: " ddt = diag_dt\n",
        625: _LOAD_STATE,
        644: "  if (diag_record) write(diag_log) time, ddt\n",
        691: "  if (diag_record) write(diag_log) vr_temp, vr_err, hr_err, errmax\n",
        698: "   if (diag_record) write(diag_log) 1, ddt, time, qr_ave_temp_idx\n",
        712: ("   if (diag_record) write(diag_log) 0, ddt, time, qr_ave_temp_idx\n"
              "   if (diag_mode == 1) exit\n"),
        721: " if (diag_record) close(diag_log)\n" + _ENDPOINT,
    }
    for line, volume, rate in zip(
        (649, 655, 661, 667, 673, 679),
        ("vr_idx", *("vr_temp",) * 5),
        ("fr", "kr2", "kr3", "kr4", "kr5", "kr6"),
        strict=True,
    ):
        edits[line] = f"""  if (diag_record) then
   do diag_k=1,riv_count
    call vr2hr({volume}(diag_k), diag_k, diag_hr(diag_k))
   enddo
   write(diag_log) {volume}, diag_hr, {rate}, qr_idx
  endif
"""
    with target.open("xb") as stream:
        for number, line in enumerate(source.read_bytes().splitlines(keepends=True), 1):
            if number in edits:
                stream.write(edits[number].encode("ascii"))
            if number == 692:
                # Keep the original rejection predicate, bypass it only in fixed trials.
                line = line.replace(b"(", b"(diag_mode == 0 .and. ", 1)
            if number != 598:
                stream.write(line)
