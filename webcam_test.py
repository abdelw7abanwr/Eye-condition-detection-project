#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
برنامج بسيط لاختبار التعرف على الوجه وتوقع العمر
"""

import os
import cv2
import numpy as np
from deepface import DeepFace
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

def test_face_detection():
    """
    اختبار بسيط للتعرف على الوجه وتوقع العمر باستخدام كاميرا الويب
    """
    # فتح كاميرا الويب
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("لا يمكن فتح كاميرا الويب. تأكد من توصيلها وتثبيت التعريفات اللازمة.")
        return
    
    print("تم فتح كاميرا الويب بنجاح.")
    print("اضغط على مفتاح 'c' لالتقاط صورة وتحليلها.")
    print("اضغط على مفتاح 'q' للخروج.")
    
    while True:
        # قراءة إطار من الكاميرا
        ret, frame = cap.read()
        
        if not ret:
            print("فشل في قراءة الإطار من الكاميرا.")
            break
        
        # عرض الإطار
        cv2.imshow('كاميرا الويب - اضغط c لالتقاط صورة، q للخروج', frame)
        
        # التحقق من المفاتيح المضغوطة
        key = cv2.waitKey(1)
        
        # إذا تم الضغط على مفتاح 'q'، اخرج من الحلقة
        if key == ord('q'):
            break
        
        # إذا تم الضغط على مفتاح 'c'، التقط صورة وحللها
        elif key == ord('c'):
            # حفظ الإطار كصورة مؤقتة
            temp_image_path = "temp_capture.jpg"
            cv2.imwrite(temp_image_path, frame)
            
            print("تم التقاط الصورة. جاري تحليلها...")
            
            try:
                # تحليل الصورة باستخدام DeepFace
                analysis = DeepFace.analyze(img_path=temp_image_path,
                                          actions=['age', 'gender', 'emotion', 'race'],
                                          enforce_detection=False,
                                          detector_backend="opencv")
                
                # عرض النتائج
                print("\n=== نتائج تحليل الوجه ===")
                
                # إذا كانت النتائج عبارة عن قاموس واحد (وجه واحد)
                if isinstance(analysis, dict):
                    analysis = [analysis]
                
                for i, result in enumerate(analysis):
                    print(f"\nالوجه رقم {i+1}:")
                    print(f"العمر: {result.get('age', 'غير معروف')}")
                    
                    gender = result.get('dominant_gender', 'غير معروف')
                    gender_ar = "ذكر" if gender == "Man" else "أنثى" if gender == "Woman" else gender
                    print(f"الجنس: {gender_ar}")
                    
                    emotion = result.get('dominant_emotion', 'غير معروف')
                    emotion_ar_map = {
                        "angry": "غاضب",
                        "disgust": "مشمئز",
                        "fear": "خائف",
                        "happy": "سعيد",
                        "sad": "حزين",
                        "surprise": "متفاجئ",
                        "neutral": "محايد"
                    }
                    emotion_ar = emotion_ar_map.get(emotion, emotion)
                    print(f"المشاعر: {emotion_ar}")
                
                # عرض الصورة مع النتائج
                img = Image.open(temp_image_path)
                draw = ImageDraw.Draw(img)
                
                # محاولة تحميل خط يدعم العربية
                try:
                    font = ImageFont.truetype("DejaVuSans.ttf", 20)
                except:
                    font = ImageFont.load_default()
                
                for i, result in enumerate(analysis):
                    region = result.get('region', None)
                    if region:
                        x, y, w, h = region['x'], region['y'], region['w'], region['h']
                        
                        # رسم مربع حول الوجه
                        draw.rectangle([(x, y), (x+w, y+h)], outline="green", width=3)
                        
                        # إعداد نص المعلومات
                        age = result.get('age', 'غير معروف')
                        gender = result.get('dominant_gender', 'غير معروف')
                        gender_ar = "ذكر" if gender == "Man" else "أنثى" if gender == "Woman" else gender
                        emotion = result.get('dominant_emotion', 'غير معروف')
                        emotion_ar = emotion_ar_map.get(emotion, emotion)
                        
                        # كتابة المعلومات
                        text = f"العمر: {age}\nالجنس: {gender_ar}\nالمشاعر: {emotion_ar}"
                        
                        # تحديد موقع النص
                        text_x = x
                        text_y = y - 60 if y > 60 else y + h + 10
                        
                        # إضافة خلفية للنص
                        text_lines = text.split('\n')
                        line_height = 20
                        for j, line in enumerate(text_lines):
                            text_width = len(line) * 10
                            draw.rectangle([(text_x, text_y + j*line_height), 
                                           (text_x + text_width, text_y + (j+1)*line_height)], 
                                          fill="black")
                            draw.text((text_x, text_y + j*line_height), line, fill="white", font=font)
                
                # حفظ وعرض الصورة المعالجة
                result_image_path = "result_capture.jpg"
                img.save(result_image_path)
                
                # عرض الصورة باستخدام matplotlib
                plt.figure(figsize=(10, 10))
                plt.imshow(np.array(img))
                plt.axis('off')
                plt.title("نتائج تحليل الوجه")
                plt.show()
                
                print(f"تم حفظ الصورة المعالجة في: {result_image_path}")
                
            except Exception as e:
                print(f"حدث خطأ أثناء تحليل الصورة: {str(e)}")
    
    # إغلاق كاميرا الويب والنوافذ
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_face_detection()
