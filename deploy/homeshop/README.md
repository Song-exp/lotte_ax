# 네이버 클라우드에서 시연 서버 실행

배포 묶음에는 안정성 상위 방송 10건과 대조 10건을 연결한 SQLite DB, 최종 학습 모델, API, 대시보드가 들어 있습니다. 기존 방송 조회용 브라우저 색인도 같은 20회만 담습니다. 기존 가상 시뮬레이터의 집계값과 공개된 타사 참고 사례는 화면에서 계속 볼 수 있습니다.

## 설정

서버 DB의 `competitor_promotion`에는 경쟁사 편성 296건이 들어 있습니다. ‘프로모션 구성’ 옆 **경쟁사 사례 보기**에 마우스를 올리거나 누르면 선택한 방송 전에 집행된 경쟁사 혜택을 확인할 수 있습니다. 시간대가 달라도 유사한 품목이 있으면 표시합니다. 기획 상세 API가 해당 방송의 과거 사례를 제공합니다.

리눅스 서버에서 아래 명령으로 압축을 풀고 파일 무결성을 확인합니다.

```sh
tar -xzf homeshop-demo-ncp.tar.gz
cd homeshop-demo
sha256sum -c SHA256SUMS
cp deploy/homeshop/.env.example deploy/homeshop/.env
chmod 600 deploy/homeshop/.env
```

AI 채팅을 연결할 때 `deploy/homeshop/.env`의 `GATEWAY_KEY`에 프로젝트 게이트웨이 키를 입력합니다. 기본 연결은 `https://gateway-us.pydantic.dev/proxy/lotte-ax-challenge`의 Responses API와 `gpt-6-sol` 모델입니다. 접속 자격을 `OPENAI_API_KEY`로 공급하는 설정도 지원합니다. 계정 인증을 사용하는 배포에서는 `DEMO_USER`와 `DEMO_PASSWORD`를 함께 설정합니다.

## 공개 도메인으로 접속

방문자는 Vercel 운영 주소로 접속합니다. NCP API 호스트의 DNS A 레코드를 서버 공인 IPv4로 연결하고, 서버 ACG에서 TCP 80과 443의 인바운드를 허용합니다. NCP 앱에는 `DEMO_USER`와 `DEMO_PASSWORD`를 설정합니다. 아래 예시의 API 도메인을 실제 주소로 바꿉니다.

```sh
cd deploy/homeshop
export API_DOMAIN=api.example.com
docker compose -p lotte-homeshop -f compose.yaml -f compose.public.yaml up -d --build
curl --fail "https://$API_DOMAIN/healthz"
```

저장소 루트에서 `python tools/package_homeshop_vercel.py 출력폴더`로 Vercel 프로젝트를 준비합니다. 출력 폴더 안에서 Vercel 프로젝트를 연결하고 운영 환경 변수 `NCP_API_ORIGIN`(HTTPS 원본 주소), `NCP_API_USER`, `NCP_API_PASSWORD`(NCP 앱 계정), `EMPLOYEE_SESSION_SECRET`(무작위 세션 서명 키, 32바이트 이상 권장)를 설정한 뒤 `vercel deploy --prod`로 배포합니다. 시연 로그인은 숫자 여섯 자리를 허용하며 `000000`을 관리자로 표시합니다. 화면과 API에서 8시간 동안 유효한 서명 쿠키를 확인합니다. Vercel 함수가 NCP로 전달하는 요청을 별도로 인증합니다. Caddy는 NCP API의 HTTPS 인증서를 발급·갱신하며 인증서를 Docker 볼륨에 보관합니다.

## 실행과 확인

Compose로 실행하면 컨테이너가 재시작 정책에 따라 서비스를 유지합니다. 컨테이너는 호스트 루프백 포트 8100으로 연결됩니다.

```sh
docker compose -f deploy/homeshop/compose.yaml up --build -d
curl --fail http://127.0.0.1:8100/healthz
docker compose -f deploy/homeshop/compose.yaml exec dashboard python deploy/homeshop/check.py --url http://127.0.0.1:8000
```

Python 3.13으로 직접 실행하는 방법도 있습니다. 표준 라이브러리로 DB를 읽고 저장된 트리를 평가합니다.

```sh
python3 -m homeshop_runtime.server --env-file deploy/homeshop/.env
```

다른 터미널에서 아래 첫 명령으로 방송·대조군·모델의 응답을 검증할 수 있습니다. 둘째 명령은 게이트웨이를 통해 현재 화면의 카드할인과 결제 부담을 설명하는 채팅 응답도 확인합니다.

```sh
python3 deploy/homeshop/check.py --env-file deploy/homeshop/.env
python3 deploy/homeshop/check.py --env-file deploy/homeshop/.env --live-llm
```

브라우저에서는 SSH 포트 전달 또는 기존 HTTPS 역방향 프록시로 서버의 루프백 포트에 연결합니다. SSH 포트 전달을 사용할 경우 로컬에서 `ssh -L 8100:127.0.0.1:8100 사용자명@서버주소`를 실행한 뒤 [시연 대시보드](http://127.0.0.1:8100/?mode=live)를 엽니다.

홈의 기획안 챗봇에서 `원티비에서 가방을 팔았던 기획안 찾아줘`를 입력하면 DB에서 찾은 방송이 대화 안의 카드로 표시됩니다. 카드를 누르면 같은 대화창이 시뮬레이터로 이동하고 해당 방송의 매출목표, 편성, 집행 조건이 채워집니다. **화면 수치 해석**은 현재 선택의 공헌이익과 비교 근거를 설명합니다. **다른 기획안 보기**는 현재 방송을 제외한 후보 카드를 보여줍니다. 왼쪽 위 롯데홈쇼핑 로고를 누르면 대화 기록·검색 결과·선택을 초기화하고 홈으로 돌아갑니다.

결과에는 예상 공헌이익, 예상 비용, 예상 매출액, 손익분기 판매수량을 표시합니다. 매출액은 총주문 기준입니다. 예상 비용은 예상 판매분 전체에 적용한 쿠폰액·적립액 또는 등록된 사은품의 매입비입니다. 손익분기 판매수량은 혜택 미적용 기본안의 공헌이익을 회수할 최소 총판매수량입니다. 카드 청구할인은 구매 1개당 할인액만 계산합니다. 모델이나 지정 사은품 자료를 교체할 때는 저장소 루트에서 `python tools/export_homeshop_kpi_inputs.py`를 실행해 모델 버전과 매입가를 갱신합니다.

프로모션은 한 번에 하나만 적용합니다. 즉시할인 5~15%, 구매적립 3~7%, 카드 청구할인 7~10%는 0.1%p 단위로, 사은품 표시가 1,000~7,000원은 100원 단위로 조절합니다. 양 끝값은 내부 관측값이며 그 사이에는 시뮬레이션용 중간값도 포함됩니다. 체크를 해제하면 미적용 상태가 됩니다.

‘AI추천으로 복원’을 누르면 해당 기획안의 비교 후보 중 예상 공헌이익이 가장 높은 안으로 돌아갑니다. 예를 들어 방송 198805의 당시 쿠폰은 12%, 모델 추천은 즉시할인 7%입니다. 공헌이익 그래프에는 추천안을 적용했을 때 미등록 대비 예상 증분 +72,955원과 같은 SKU에서 12% 쿠폰을 집행한 방송과 대조 방송의 실제 차이 +156,080원이 각각 표시됩니다. ‘경쟁사 사례 보기’에 마우스를 올리면 유사한 타사 방송의 공개 구매 조건을 확인할 수 있습니다.

`/?mode=simulator`로 직접 접속하면 시연 DB에서 당시 집행안의 예상 공헌이익 증분이 가장 큰 방송을 불러옵니다.

최종 방송 모델은 사은품 제공 유무를 학습했고, 사은품 표시가는 구매당 혜택액에 반영합니다. 카드할인 선택 시 구매당 청구할인액을 계산하며, 카드 적용안의 공헌이익은 미추정입니다. 슬라이더에서 카드 청구할인을 선택한 뒤 채팅에 `결제 부담은 얼마야?`라고 물으면 현재 화면과 같은 금액을 설명합니다. [아키텍처 보기](http://127.0.0.1:8100/model-architecture.html)
