input/ 파일 안내
================

실제 실행용 (복사해서 고쳐 쓰기)
  run_gpu.in               GPU, 새로 시작 (랜덤 배치 + Maxwellian), 논문 설정 기본값
  run_gpu_fortran.in       GPU, 구 Fortran 덤프에서 시작 (81920 위치최적화 파일용으로 채워둠,
                           파일 경로와 start_step만 고치면 됨)
  -> ./md_sim_gpu input/run_gpu.in
  -> CPU로 돌리려면 backend=cpu 로 바꾸고 ./md_sim 사용

유속 relaxation (FlowInit 덤프 + species a/b 에 x방향 +u/-u)
  flow_relax/flow_u2.0.in  u = 2.0   -> output/flow_u2.0_G0.1/
  flow_relax/flow_u1.0.in  u = 1.0   -> output/flow_u1.0_G0.1/
  flow_relax/flow_u0.5.in  u = 0.5   -> output/flow_u0.5_G0.1/
  flow_relax/flow_u0.1.in  u = 0.1   -> output/flow_u0.1_G0.1/
  flow_relax/flow_u2.0_cont.in  u=2 런을 t=40 의 체크포인트에서 이어서 t=300 까지
                           -> output/flow_u2.0_G0.1_cont/  (drift 키 없음: 유속은 이미 속도에 있음)
  -> 실행하는 폴더 아래에 FlowInit/t=  0.0010_pos.csv, _vel.csv (원본, 유속 없음) 가
     있어야 함. 유속은 species<k>_drift 키로 읽을 때 더해짐.
  -> FlowInit/u2.0 등 유속이 이미 들어간 덤프는 Fortran 코드용/확인용.
     md_sim 에서 그 파일을 쓸 거면 drift 키를 지울 것 (두 번 더해짐).

실행 폴더 (run_dir=on, 기본)
  <run_root>/<이름>/<이름>Data/   timeseries.csv, setup.in(입력 사본), run_info.txt
  <run_root>/<이름>/dump/         덤프
  <이름> = run_name 이 있으면 그것, 없으면 D=YYYYMMDD+T=HHMMSS (로컬 시각)
  같은 이름이 있으면 _2, _3 ... 을 붙임 (덮어쓰지 않음)
  output_file / dump_dir 키는 이 모드에서 무시됨. 예전 방식은 run_dir=off.
  timeseries.csv 의 U<k>_x, U<k>_y, U<k>_z = species k 의 평균 속도 (유속)

테스트가 사용하는 파일 (지우거나 고치지 말 것)
  params_backend_check.in  make gpu-main-test, tests/test_restart.sh
  fortran_example/         make test (Fortran 덤프 왕복 검사) -- setup.in 런의 t=0.001 덤프
  params_fortran_import.in fortran_example 를 읽는 CPU 예제

이전 단계의 예제 (참고용, 실행에는 위 템플릿 권장)
  params.in                인자 없이 ./md_sim 실행 시 기본값. 1종, conventional mode
  params_gamma_mode.in     gamma mode 1종 예제
  params_two_species.in    gamma mode 2종 (질량비 1:4) 예제
  particles_example.in     init_mode=file 형식 예시 (2입자)

고차 모멘트 (M02 ... M32) 는 기본으로 Data 폴더에 M<l><k>.csv 로 저장됨.
진행 상황은 progress_seconds 간격으로 한 줄씩 출력. 초기 속도분포 생성기 vel_dist 와
함께 docs/MOMENTS_AND_VEL_DIST.txt 참고.

여러 런을 스크립트로 걸어둘 때는 먼저 검사:
  python3 tools/check_inputs/md_check.py run_all.sh   (docs/CHECK_INPUTS.txt)

입력 키 전체 목록은 README.md, Fortran 관련 주의사항은 docs/FORTRAN_INTEROP.txt.
