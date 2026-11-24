// The public demo accepts catalog filters, metric questions and dashboard help.
// Every word must be recognized. A matching topic in a longer unrelated sentence is insufficient.
const searchTopics = `기획안 기획 방송 상품 상품명 품목 품목군 카테고리 분류 중분류 채널 시간대 시간 날짜 할인율 적립률 혜택률 할인쿠폰
쿠폰 즉시할인 즉할 할인 구매적립 적립금 포인트적립 포인트 적립 구매사은품 사은품 증정품 혜택 프로모션
원티브이 원티비 원tv one-tv one_tv onetv live 라이브 생방송 녹화방송 재방송 재방 생방 녹화
목표 금액 가격 판매가 공헌이익 이익 안정성 안정 변동성 변동폭 순위 효과 증분 매출 판매 세트`;
const screenTopics = `대시보드 화면 수치 값 숫자 지표 결과 그래프 막대 비교 차이 대조 실측 예측 추정
기본안 제안안 집행안 추천안 추천 권장 보류 집행 진행 판단 근거 이유 공헌 예상 수익
매출액 순매출 총주문 총주문액 주문 판매량 주문량 수량 판매수량 손익분기점 손익분기 지점 회수
비용 판촉비 매입비 원가 비용액 액면 적립액 할인액 혜택액 카드 청구할인 청구 결제 부담 부담액
달성률 목표액 목표금액 증가 감소 증감 조건 현재 기준 변화 영향 적용 설정 등록 미적용
경쟁사 타사 사례 시뮬레이션 쿠폰액 계산 방식 계산식 산식`;
const helpTopics = `설명서 사용법 조작법 조정 조절 슬라이더 버튼 복원 로고 홈 선택 방법 기능 시뮬레이터`;
const followups = `그중 그중에서 그다음 첫번째 두번째 세번째 첫째 둘째 셋째 첫번 두번 세번 번째`;
const language = `오늘 당시 과거 최근 이번 다음 전에 이후 이전 지난 모두 전체 전부 다른 같은 비슷한 유사 관련
현재 선택한 적용된 선택된 예상되는 집행한 판매한 팔았던 나온 나오는 기준으로 대해서 대한 때
이상 이하 미만 초과 사이 상위 하위 top 오름차순 내림차순 높은 낮은 많은 적은 큰 작은
가장 제일 최고 최저 높은순 낮은순 정렬 제외 제외한 제외하고 말고 빼고 또는 혹은 이거나
해당 목록 리스트 보기 보여 보여줘 보여주세요 보여줄래 보여줄수 있어 찾아 찾아줘 찾아주세요 찾아줄래
검색 검색해 검색해줘 조회 조회해 전환 살펴보기 설명 해석 알려 알려줘 알려주세요 알려줄래
의미 뜻 요약 해줘 해주세요 줘 주세요 해줄래 해줄수 부탁해 부탁드립니다 이유는
무엇 무엇인가 얼마 얼마야 얼마예요 얼마인가요 얼마인지 얼마인가 몇 얼마나 얼마나더 왜 어떻게
어디서 어디에 어떤 뭘 뭐야 뭐지 뭐예요 뭔가요 뭐가 뭔지 무엇인지 어떻게하면
필요 필요해 필요한 필요한가요 필요해요 팔아야 팔면 팔아야해 판매해야 팔았 판매할 해 해요 하나요 하나 하는지
되는지 되나요 되나 되지 돼 돼요 되려면 되려나 나오지 나왔어 나왔나요 나와요 나온거야
볼수 있을까 있을까요 있나요 있나 있으면 있는 있어서 없어 없는 없이 되는 한 건 개
일 월 년 원 천 만 억 퍼센트 프로 위 순 개만 건만 두 세 총 전 후 더 꼭 좀 다시
구매 한정 결정 대기 중 인 하고 와 과 이랑 로만 에서만 으로는 으로만 으로 에서 부터 까지
에는 에게 에 을 를 은 는 가 이 의 도 만 로 랑 한테 이면 하면 할 때만 경우 보다
이게 이거 이번 그 이 저 이건 그건 거 건가요 거야 야 요 인가요 인가 인지 일까 인데
이면 되는 됩니다 인가요 입니다 한가요 있지 확인 확인해 근데 그럼 그리고
모든 콘텐츠 제품 시연 회차 진행한 진행했던 판매했던 팔았었던 적용한 등록한 했던 판
골라줘 보고싶어 보여주실래요 찾아주실래요 순서 좋은 낮게 정도 바꾸면 바꾸는 바꿔 변경
조정하면 알려줄수 쓸수 어떻게쓰는지 몇번째 건지 게 있을 때도 예요 이에요 어느 알려주실래요`;
const stock = new Set(["프로모션 결정 대기 중인 기획안 모두 보기", "방송 10개 모두 보기",
  "다른 기획안 보기", "화면 수치 해석", "대시보드 설명서"]);
const words = text => text.toLowerCase().split(/\s+/).filter(Boolean);
const clean = text => text.normalize("NFKC").trim().replace(/\s+/gu, " ");
const normalized = text => text.normalize("NFKC").toLowerCase().replace(/\s+/gu, "");
const escape = word => word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const outside = "이 채팅에서는 기획안 검색, 현재 화면의 수치 해석, 대시보드 사용법을 도와드립니다.";
const chatFields = new Set(["message", "history", "broadcast_id", "setting", "proposal", "goal_krw"]);
const searchFields = new Set(["query", "history"]);
const historyFields = new Set(["role", "text", "broadcast_ids"]);
const knownFields = (input, allowed) => input !== null && typeof input === "object" &&
  !Array.isArray(input) && Object.keys(input).every(key => allowed.has(key));

export function createQuestionPolicy(catalog) {
  const ids = new Set(catalog.ids);
  const catalogTerms = new Set([...catalog.terms.map(normalized), ...words(searchTopics)]);
  const topics = new Set([...catalogTerms, ...words(screenTopics), ...words(helpTopics)]);
  const references = new Set(words(followups));
  const tokens = [...new Set([...topics, ...references, ...words(language)])].sort((a,b) => b.length - a.length);
  const token = new RegExp(tokens.map(escape).join("|") + "|[0-9]+(?:[,.][0-9]+)*|[%?!.,~+·/():\\-]", "uy");

  function accepts(text, hasReferences, selected = false) {
    if (stock.has(text.trim())) return true;
    const query = normalized(text);
    if (ids.has(Number(query)) && /^\d{6}$/.test(query)) return true;
    let pos = 0, subject = false;
    while (pos < query.length) {
      token.lastIndex = pos;
      const match = token.exec(query);
      if (!match) return false;
      pos = token.lastIndex;
      if (topics.has(match[0]) || (hasReferences && references.has(match[0]))) subject = true;
    }
    return subject || (selected && /(?:몇|\d+)개.{0,4}(?:팔아야|판매해야)/u.test(query));
  }

  return function check(route, input) {
    const search = route === "search";
    const field = search ? "query" : "message";
    const text = input?.[field];
    if (!knownFields(input, search ? searchFields : chatFields) || typeof text !== "string" ||
        !text.trim() || text.length > (search ? 500 : 2000)) return {invalid:true};
    const history = input.history === undefined ? [] : input.history;
    if (!Array.isArray(history) || history.length > 12) return {invalid:true};
    const safeHistory = [];
    let hasReferences = false;
    for (const turn of history) {
      if (!knownFields(turn, historyFields) || !["user","assistant"].includes(turn.role) || typeof turn.text !== "string" ||
          !turn.text.trim() || turn.text.length > 500) return {invalid:true};
      const refs = turn.broadcast_ids === undefined ? [] : turn.broadcast_ids;
      if (!Array.isArray(refs) || refs.length > 10 || !refs.every(id => ids.has(id)) ||
          new Set(refs).size !== refs.length) return {invalid:true};
      if (turn.role === "assistant") {
        if (refs.length) {
          safeHistory.push({role:"assistant",text:"기획안 검색 결과",broadcast_ids:refs});
          hasReferences = true;
        }
      } else if (accepts(turn.text, hasReferences)) {
        safeHistory.push({role:"user",text:clean(turn.text)});
      }
    }
    if (!accepts(text, hasReferences, !search && ids.has(input.broadcast_id))) {
      const result = {scope:"out_of_scope",answer:outside,plans:[],count:0,tool_calls:[]};
      if (search) Object.assign(result,{method:"out_of_scope",model:null});
      return {local:result};
    }
    let approved = clean(text);
    if (!search && ids.has(input.broadcast_id) && input.setting &&
        !/찾|검색|목록|다른|설명서|조정|변경|복원/.test(approved) &&
        /손익\s*분기|예상\s*비용|판촉비|쿠폰\s*비용|사은품\s*매입비|(?:몇|\d+)\s*개.{0,5}(?:팔아야|판매해야)/u.test(approved)) {
      approved = "현재 화면의 공헌이익을 설명해줘.";
    }
    return {payload:{...input,[field]:approved,history:safeHistory}};
  };
}
