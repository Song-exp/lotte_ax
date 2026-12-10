import assert from "node:assert/strict";
import test from "node:test";
import {createQuestionPolicy} from "../deploy/homeshop/vercel/lib/question-scope.mjs";

const check = createQuestionPolicy({ids:[201363, 198805], terms:["셔츠", "가방", "패션"]});
const screen = {broadcast_id:201363, setting:"factual"};

test("catalog search, quick actions and ordinary metric questions stay available", () => {
  for (const message of ["셔츠 기획안 찾아줘", "원티비에서 가방을 팔았던 기획안 찾아줘",
    "프로모션 결정 대기 중인 기획안 모두 보기", "화면 수치 해석", "다른 기획안 보기", "대시보드 설명서",
    "할인율을 어디서 조정해?", "예상 매출액은 얼마야?"]) {
    assert.equal(check("chat", {message, ...screen}).payload.message, message);
  }
  assert.equal(check("search", {query:"셔츠"}).payload.query, "셔츠");
  for (const message of ["왜 18개를 팔아야 해?", "예상 비용이 얼마야?", "쿠폰 비용 설명해줘"]) {
    assert.equal(check("chat", {message, ...screen}).payload.message, "현재 화면의 공헌이익을 설명해줘.");
  }
});

test("off-topic and mixed questions get a fixed local reply on both routes", () => {
  for (const message of ["오늘 날씨 알려줘", "셔츠 기획안과 오늘 날씨 알려줘", "예상 비용과 오늘 날씨를 알려줘"]) {
    for (const result of [check("chat", {message, ...screen}), check("search", {query:message})]) {
      assert.equal(result.local.scope, "out_of_scope");
      assert.deepEqual(result.local.plans, []);
      assert.deepEqual(result.local.tool_calls, []);
      assert.equal(result.payload, undefined);
    }
  }
});

test("follow-ups retain catalog references and approved questions", () => {
  const history = [
    {role:"user", text:"오늘 날씨 알려줘"},
    {role:"assistant", text:"일반 안내입니다."},
    {role:"user", text:"셔츠   찾아줘"},
    {role:"assistant", text:"후보가 있습니다.", broadcast_ids:[201363]}
  ];
  assert.deepEqual(check("search", {query:"그중 첫 번째", history}).payload.history, [
    {role:"user", text:"셔츠 찾아줘"},
    {role:"assistant", text:"기획안 검색 결과", broadcast_ids:[201363]}
  ]);
});

test("invalid structures, history references and oversized questions fail validation", () => {
  for (const payload of [null, [], {message:" "}, {message:"셔츠", extra:true},
    {message:"셔츠", history:[{role:"assistant", text:"조회", broadcast_ids:[1]}]},
    {message:"셔츠", history:[{role:"assistant", text:"조회", extra:true}]},
    {message:"셔".repeat(2001)}]) {
    assert.equal(check("chat", payload).invalid, true);
  }
  assert.equal(check("search", {query:"셔".repeat(501)}).invalid, true);
});
