"""
TTS 배치 처리 예시 - 단일 vs 배치 성능 비교
"""

import time
import numpy as np
from pathlib import Path
from style_bert_vits2.tts_model import TTSModel
from style_bert_vits2.constants import Languages

class TTSBatchDemo:
    def __init__(self):
        """TTS 배치 처리 데모 클래스"""
        model_dir = Path("model_assets/anya")
        self.model = TTSModel(
            model_path=model_dir / "anya_e100_s500.safetensors",
            config_path=model_dir / "config.json",
            style_vec_path=model_dir / "style_vectors.npy",
            device="cuda"
        )
        print("🔄 모델 로딩 중...")
        self.model.load()
        print("✅ 모델 로딩 완료")
    
    def single_processing_demo(self, texts):
        """단일 처리 방식 데모"""
        print("\n📝 단일 처리 방식:")
        print("-" * 50)
        
        start_time = time.time()
        results = []
        
        for i, text in enumerate(texts, 1):
            print(f"  {i}. '{text}' 처리 중...")
            text_start = time.time()
            
            sr, audio = self.model.infer(
                text=text,
                language=Languages.JP,
                speaker_id=0
            )
            
            text_time = time.time() - text_start
            results.append((sr, audio))
            print(f"     소요시간: {text_time:.3f}초")
        
        total_time = time.time() - start_time
        print(f"\n📊 단일 처리 결과:")
        print(f"   총 처리시간: {total_time:.3f}초")
        print(f"   평균 시간/문장: {total_time/len(texts):.3f}초")
        
        return results, total_time
    
    def batch_processing_demo(self, texts):
        """배치 처리 방식 데모"""
        print("\n🚀 배치 처리 방식:")
        print("-" * 50)
        
        # 방법 1: 단순 연결
        combined_text = " ".join(texts)
        print(f"  결합된 텍스트: '{combined_text}'")
        
        start_time = time.time()
        sr, audio = self.model.infer(
            text=combined_text,
            language=Languages.JP,
            speaker_id=0
        )
        batch_time = time.time() - start_time
        
        print(f"\n📊 배치 처리 결과:")
        print(f"   총 처리시간: {batch_time:.3f}초")
        print(f"   평균 시간/문장: {batch_time/len(texts):.3f}초")
        
        return (sr, audio), batch_time
    
    def smart_batch_demo(self, texts):
        """똑똑한 배치 처리 (구분자 사용)"""
        print("\n🧠 똑똑한 배치 처리:")
        print("-" * 50)
        
        # 구분자로 연결 (나중에 분리 가능)
        separator = " [SEP] "
        combined_text = separator.join(texts)
        print(f"  구분자 포함 텍스트: '{combined_text}'")
        
        start_time = time.time()
        sr, audio = self.model.infer(
            text=combined_text,
            language=Languages.JP,
            speaker_id=0
        )
        smart_batch_time = time.time() - start_time
        
        print(f"\n📊 똑똑한 배치 결과:")
        print(f"   총 처리시간: {smart_batch_time:.3f}초")
        print(f"   평균 시간/문장: {smart_batch_time/len(texts):.3f}초")
        
        # 구분자 기준으로 오디오를 나눌 수 있음 (추후 구현 가능)
        print(f"   💡 나중에 [SEP] 위치를 찾아서 오디오를 분할할 수 있음")
        
        return (sr, audio), smart_batch_time
    
    def adaptive_batch_demo(self, texts, max_length=50):
        """적응형 배치 처리 (길이에 따라 조절)"""
        print(f"\n🎯 적응형 배치 처리 (최대 {max_length}자):")
        print("-" * 50)
        
        batches = []
        current_batch = []
        current_length = 0
        
        for text in texts:
            # 현재 배치에 추가했을 때 길이 확인
            new_length = current_length + len(text)
            
            if new_length <= max_length and current_batch:
                # 길이가 허용 범위 내면 추가
                current_batch.append(text)
                current_length = new_length
            else:
                # 길이 초과하면 현재 배치 저장하고 새 배치 시작
                if current_batch:
                    batches.append(current_batch)
                current_batch = [text]
                current_length = len(text)
        
        # 마지막 배치 추가
        if current_batch:
            batches.append(current_batch)
        
        print(f"  📦 생성된 배치 수: {len(batches)}")
        for i, batch in enumerate(batches):
            batch_text = " ".join(batch)
            print(f"     배치 {i+1}: '{batch_text}' (길이: {len(batch_text)})")
        
        # 각 배치별로 처리
        start_time = time.time()
        results = []
        
        for i, batch in enumerate(batches):
            batch_text = " ".join(batch)
            sr, audio = self.model.infer(
                text=batch_text,
                language=Languages.JP,
                speaker_id=0
            )
            results.append((sr, audio))
        
        adaptive_time = time.time() - start_time
        
        print(f"\n📊 적응형 배치 결과:")
        print(f"   총 처리시간: {adaptive_time:.3f}초")
        print(f"   평균 시간/문장: {adaptive_time/len(texts):.3f}초")
        print(f"   배치 당 평균시간: {adaptive_time/len(batches):.3f}초")
        
        return results, adaptive_time

def main():
    """메인 실행 함수"""
    print("🎤 TTS 배치 처리 성능 비교 데모")
    print("=" * 60)
    
    # 테스트할 텍스트들
    test_texts = [
        "안녕하세요",
        "좋은 하루 되세요", 
        "감사합니다",
        "오늘 날씨가 좋네요",
        "TTS 테스트입니다"
    ]
    
    print("📝 테스트할 텍스트:")
    for i, text in enumerate(test_texts, 1):
        print(f"   {i}. '{text}'")
    
    # 데모 실행
    demo = TTSBatchDemo()
    
    # 1. 단일 처리
    single_results, single_time = demo.single_processing_demo(test_texts)
    
    # 2. 배치 처리 
    batch_result, batch_time = demo.batch_processing_demo(test_texts)
    
    # 3. 똑똑한 배치
    smart_result, smart_time = demo.smart_batch_demo(test_texts)
    
    # 4. 적응형 배치
    adaptive_results, adaptive_time = demo.adaptive_batch_demo(test_texts)
    
    # 성능 비교
    print("\n🏆 성능 비교 결과:")
    print("=" * 60)
    
    speedup_batch = single_time / batch_time
    speedup_smart = single_time / smart_time
    speedup_adaptive = single_time / adaptive_time
    
    print(f"단일 처리:     {single_time:.3f}초 (기준)")
    print(f"배치 처리:     {batch_time:.3f}초 ({speedup_batch:.1f}배 빠름)")
    print(f"똑똑한 배치:   {smart_time:.3f}초 ({speedup_smart:.1f}배 빠름)")
    print(f"적응형 배치:   {adaptive_time:.3f}초 ({speedup_adaptive:.1f}배 빠름)")
    
    print(f"\n💡 배치 처리의 장점:")
    print(f"   ⚡ 속도: 최대 {max(speedup_batch, speedup_smart, speedup_adaptive):.1f}배 빠름")
    print(f"   💾 메모리: GPU 메모리 효율적 사용")
    print(f"   🔄 오버헤드: 모델 로딩/언로딩 최소화")
    
    print(f"\n📋 사용 권장사항:")
    print(f"   • 짧은 문장 여러 개: 배치 처리")
    print(f"   • 긴 텍스트: 적응형 배치")  
    print(f"   • 실시간 서비스: 100-200ms 단위로 배치 수집")
    print(f"   • 개별 결과 필요: 구분자([SEP]) 사용")

if __name__ == "__main__":
    main()