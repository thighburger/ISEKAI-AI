import numpy as np

# 기본 Neutral 스타일 벡터 (현재 anya 모델의 스타일 벡터) - float32로 변환
neutral_vector = np.array([[ 5.64427748e-02, -1.55517459e-01,  1.01480268e-01, -2.44869113e-01,
  -1.08724963e-02, -3.51128131e-01, -4.52938154e-02,  5.01466505e-02,
   1.95578784e-01,  1.73421815e-01,  2.39313647e-01,  4.34169061e-02,
  -5.92472441e-02,  1.14872649e-01, -6.68389797e-02, -2.14829773e-01,
  -1.03681780e-01, -1.36749342e-01,  1.58190161e-01, -8.57747495e-02,
  -7.27922842e-02, -8.72095972e-02,  2.49504372e-01,  2.61639003e-02,
  -1.39818996e-01,  3.59521583e-02,  2.16335943e-03, -1.73465516e-02,
  -6.53931051e-02,  6.93356469e-02,  2.57959485e-01,  2.78444234e-02,
   4.59808856e-04,  1.04516305e-01, -1.41542573e-02,  1.08687356e-01,
   1.21321842e-01, -1.25280097e-01, -1.85040504e-01, -2.83903509e-01,
   3.63967195e-02,  1.98142365e-01, -1.30917206e-01,  6.68976605e-02,
  -3.03757600e-02,  1.06627405e-01,  1.54437169e-01,  5.64370770e-03,
  -1.36713013e-02,  8.95819291e-02,  9.70047805e-03,  1.79305911e-01,
  -4.23575453e-02, -8.48898888e-02,  6.08014390e-02, -1.77136093e-01,
  -6.39431924e-03, -2.62698391e-03, -1.57513261e-01,  1.51134491e-01,
   9.56497863e-02,  5.05885892e-02, -6.29368722e-02,  1.09800898e-01,
   5.21638505e-02,  1.47437915e-01, -1.53263658e-01,  7.06089148e-03,
   1.32829353e-01,  2.57457346e-01, -9.75449607e-02, -5.47417030e-02,
   1.39181152e-01,  8.22665840e-02,  4.96370643e-02,  2.13778615e-01,
   8.03488493e-02, -8.94296169e-03,  6.24595284e-02,  4.04220633e-02,
   3.33774164e-02,  1.86679158e-02, -4.24539149e-02,  3.91004421e-02,
   5.65521829e-02, -1.38025656e-01, -2.04348803e-01,  1.17116474e-01,
   1.52027234e-02, -9.26421117e-03,  1.05716370e-01, -1.48565739e-01,
   9.19714794e-02,  1.57771781e-01, -4.52829618e-03, -1.27843931e-01,
   1.47648320e-01,  9.18857828e-02,  2.10382730e-01, -6.27133772e-02,
  -1.76053464e-01, -1.92111388e-01,  1.15259752e-01,  2.08414998e-02,
   3.68436053e-02, -1.62264109e-01,  1.53235346e-01, -3.13821174e-02,
   7.91719370e-03,  1.13630267e-02,  1.34571880e-01, -9.93339866e-02,
  -1.59203857e-01, -1.51352748e-01,  1.40631950e-04,  7.90785104e-02,
  -7.78650641e-02,  8.05104710e-03,  2.27537006e-02,  1.96426418e-02,
   9.98764019e-03, -1.08074229e-02,  2.24850610e-01,  1.99590083e-02,
  -6.56407624e-02, -3.45420055e-02, -5.41100390e-02,  1.00433649e-02,
  -2.19339997e-01, -1.32679626e-01, -2.02885106e-01, -2.97454502e-02,
  -2.48396471e-01, -1.16727307e-01, -1.37687638e-01, -1.81476578e-01,
   7.25698322e-02,  9.52593759e-02, -5.56409061e-02,  7.29509890e-02,
   1.02958279e-02, -1.57154933e-01, -1.08356118e-01,  1.62367791e-01,
   3.62421088e-02, -1.37262270e-02,  1.39853686e-01, -9.18869749e-02,
   2.23785996e-01, -2.07071695e-02, -2.34399159e-02,  2.84640286e-02,
   2.42355280e-02,  4.21409234e-02,  6.40821690e-03, -1.93530191e-02,
  -1.36315912e-01, -2.84635667e-02,  6.85110465e-02,  6.90760091e-02,
  -8.30270201e-02,  1.47882923e-01, -1.01845585e-01,  9.14185941e-02,
  -8.65210071e-02, -1.87199250e-01, -1.61087438e-01,  1.66929699e-03,
  -1.73824564e-01,  3.55423009e-03,  1.29217386e-01, -2.24031731e-01,
   6.46805540e-02,  4.01736386e-02, -4.63921664e-04,  4.16065156e-02,
  -1.58248678e-01, -1.35424927e-01, -1.98253378e-01, -2.11259797e-01,
  -9.36682373e-02, -1.60852000e-01, -1.44901544e-01,  2.53574669e-01,
   1.03104010e-01,  2.10658506e-01, -1.25450075e-01,  1.83012158e-01,
  -6.57967776e-02, -3.33996825e-02,  5.08141145e-02, -1.10934421e-01,
   1.01925626e-01, -1.22865930e-01,  5.75662553e-02,  1.85374573e-01,
   1.88843742e-01,  9.12311450e-02,  9.81825143e-02, -6.91251596e-03,
  -3.91509831e-02,  1.14084505e-01, -7.18647540e-02,  1.08654223e-01,
   1.54618844e-01,  5.32266963e-03,  2.05667451e-01, -1.77668855e-01,
   7.65135288e-02,  3.96579206e-02,  1.11215651e-01,  5.30906245e-02,
  -8.30648839e-03, -1.36964723e-01,  2.59974778e-01,  5.87600544e-02,
  -1.91709131e-01,  6.12605624e-02, -1.10205732e-01, -1.41543793e-02,
  -1.87063608e-02,  1.55887693e-01, -4.87277098e-02,  3.02141577e-01,
   1.28146246e-01, -1.78396612e-01,  5.39142676e-02, -1.30394369e-01,
  -1.06020868e-01,  6.54590353e-02,  8.68150890e-02, -3.46913077e-02,
   1.11913323e-01,  1.02585278e-01,  7.94370621e-02, -2.22548440e-01,
  -9.34067816e-02, -1.49291977e-02,  6.05436154e-02, -1.94373429e-01,
   1.04414951e-02, -7.62041882e-02, -1.57149136e-02, -1.18391015e-01,
  -3.62783521e-01, -1.40999347e-01,  9.68083888e-02, -4.35094163e-02,
  -2.31723621e-01,  1.82306580e-02, -1.14140652e-01, -7.39078596e-02,
   3.89764756e-02,  1.42970055e-01,  1.12698592e-01, -2.77965479e-02]], dtype=np.float32)

def create_emotion_style_vectors():
    """
    기본 Neutral 벡터를 바탕으로 감정별 스타일 벡터를 생성합니다.
    각 감정에 따라 특정 차원의 값들을 더 크게 조정하여 뚜렷한 감정 표현을 만듭니다.
    """
    
    # 스타일 벡터들을 저장할 배열 (6개 스타일: Neutral + 5개 감정) - float32로 초기화
    style_vectors = np.zeros((6, neutral_vector.shape[1]), dtype=np.float32)
    
    # 첫 번째는 기본 Neutral 스타일
    style_vectors[0] = neutral_vector[0].copy()
    
    # 각 감정별로 스타일 벡터 생성 (더 큰 변화량으로)
    emotions = ['Happy', 'Sad', 'Angry', 'Excited', 'Calm']
    
    for i, emotion in enumerate(emotions, start=1):
        # 기본 벡터 복사 (float32 유지)
        emotion_vector = neutral_vector[0].copy().astype(np.float32)
        
        if emotion == 'Happy':
            # Happy: 긍정적인 차원들 대폭 강화, 밝은 톤
            emotion_vector[8:15] = (emotion_vector[8:15] * 2.0 + 0.3).astype(np.float32)
            emotion_vector[22:28] = (emotion_vector[22:28] * 1.8 + 0.2).astype(np.float32)
            emotion_vector[45:52] = (emotion_vector[45:52] * 1.6 + 0.15).astype(np.float32)
            emotion_vector[180:190] = (emotion_vector[180:190] + 0.4).astype(np.float32)
            emotion_vector[69:75] = (emotion_vector[69:75] * 1.7 + 0.25).astype(np.float32)
            # 전체적으로 더 밝게
            emotion_vector = np.clip(emotion_vector * 1.2 + 0.1, -0.8, 0.8).astype(np.float32)
            
        elif emotion == 'Sad':
            # Sad: 낮은 에너지, 우울한 특성 대폭 강화
            emotion_vector[1:8] = (emotion_vector[1:8] * 0.3 - 0.3).astype(np.float32)
            emotion_vector[15:22] = (emotion_vector[15:22] * 0.5 - 0.25).astype(np.float32)
            emotion_vector[95:105] = (emotion_vector[95:105] * 0.4 - 0.2).astype(np.float32)
            emotion_vector[200:210] = (emotion_vector[200:210] - 0.4).astype(np.float32)
            emotion_vector[120:130] = (emotion_vector[120:130] * 0.6 - 0.2).astype(np.float32)
            # 전체적으로 더 어둡게
            emotion_vector = np.clip(emotion_vector * 0.7 - 0.15, -0.8, 0.8).astype(np.float32)
            
        elif emotion == 'Angry':
            # Angry: 강렬함, 날카로움 대폭 증가
            emotion_vector[30:40] = (emotion_vector[30:40] * 3.0 + 0.5).astype(np.float32)
            emotion_vector[70:80] = (emotion_vector[70:80] * 2.5 + 0.4).astype(np.float32)
            emotion_vector[120:130] = (emotion_vector[120:130] * 2.2 + 0.3).astype(np.float32)
            emotion_vector[150:160] = (emotion_vector[150:160] * 2.0 + 0.35).astype(np.float32)
            emotion_vector[90:100] = (emotion_vector[90:100] * 2.8 + 0.4).astype(np.float32)
            # 전체적으로 더 강렬하게
            emotion_vector = np.clip(emotion_vector * 1.5 + 0.2, -0.8, 0.8).astype(np.float32)
            
        elif emotion == 'Excited':
            # Excited: 매우 높은 에너지, 극도의 역동성
            emotion_vector[8:18] = (emotion_vector[8:18] * 3.5 + 0.6).astype(np.float32)
            emotion_vector[40:50] = (emotion_vector[40:50] * 2.8 + 0.5).astype(np.float32)
            emotion_vector[85:95] = (emotion_vector[85:95] * 3.0 + 0.45).astype(np.float32)
            emotion_vector[170:180] = (emotion_vector[170:180] * 2.5 + 0.4).astype(np.float32)
            emotion_vector[220:230] = (emotion_vector[220:230] * 2.2 + 0.35).astype(np.float32)
            # 전체적으로 매우 활발하게
            emotion_vector = np.clip(emotion_vector * 1.8 + 0.3, -0.8, 0.8).astype(np.float32)
            
        elif emotion == 'Calm':
            # Calm: 극도의 안정성, 평온함
            emotion_vector = (emotion_vector * 0.5).astype(np.float32)
            emotion_vector[60:70] = (emotion_vector[60:70] + 0.2).astype(np.float32)
            emotion_vector[110:120] = (emotion_vector[110:120] * 0.3 + 0.1).astype(np.float32)
            emotion_vector[190:200] = (emotion_vector[190:200] + 0.15).astype(np.float32)
            emotion_vector[240:250] = (emotion_vector[240:250] * 0.6 + 0.1).astype(np.float32)
            # 전체적으로 더 차분하게
            emotion_vector = np.clip(emotion_vector * 0.6 + 0.05, -0.8, 0.8).astype(np.float32)
        
        # 벡터를 float32로 확실히 변환
        emotion_vector = emotion_vector.astype(np.float32)
        style_vectors[i] = emotion_vector
    
    return style_vectors

def main():
    print("anya 모델에 강화된 감정 스타일 벡터를 생성합니다...")
    
    # 감정 스타일 벡터 생성
    new_style_vectors = create_emotion_style_vectors()
    
    # 데이터 타입 확인 및 float32로 변환
    new_style_vectors = new_style_vectors.astype(np.float32)
    
    # style_vectors.npy 파일로 저장
    output_path = '/home/jovyan/Style-Bert-VITS2/model_assets/anya/style_vectors.npy'
    np.save(output_path, new_style_vectors)
    
    print(f"강화된 스타일 벡터가 생성되었습니다!")
    print(f"저장 경로: {output_path}")
    print(f"스타일 수: {new_style_vectors.shape[0]}")
    print(f"벡터 차원: {new_style_vectors.shape[1]}")
    print(f"데이터 타입: {new_style_vectors.dtype}")
    print("\n사용 가능한 스타일:")
    styles = ['Neutral', 'Happy', 'Sad', 'Angry', 'Excited', 'Calm']
    for i, style in enumerate(styles):
        print(f"  {i}: {style}")
    
    # 벡터 값 범위 확인
    print(f"\n벡터 값 통계:")
    print(f"최솟값: {new_style_vectors.min():.6f}")
    print(f"최댓값: {new_style_vectors.max():.6f}")
    print(f"평균값: {new_style_vectors.mean():.6f}")
    
    # 스타일 간 차이 확인
    print('\n스타일 간 유클리드 거리 (강화 후):')
    from scipy.spatial.distance import euclidean
    for i in range(1, new_style_vectors.shape[0]):
        dist = euclidean(new_style_vectors[0], new_style_vectors[i])
        print(f'Neutral vs {styles[i]}: {dist:.3f}')
    
    print("\n✅ anya 모델에 강화된 감정 스타일이 성공적으로 추가되었습니다!")
    print("이제 웹 UI에서 뚜렷하게 구분되는 감정으로 음성을 생성할 수 있습니다.")

if __name__ == "__main__":
    main()