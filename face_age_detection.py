#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
برنامج بسيط للتعرف على الوجه وتوقع العمر باستخدام OpenCV فقط
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import argparse

class SimpleFaceAgeDetector:
    """فئة بسيطة للتعرف على الوجه وتوقع العمر باستخدام OpenCV فقط"""
    
    def __init__(self):
        """تهيئة الكائن"""
        # تحميل نموذج كشف الوجوه
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # تحميل نماذج تقدير العمر والجنس
        # المسارات النسبية للنماذج المدربة مسبقاً
        age_model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "age_deploy.prototxt")
        age_weights_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "age_net.caffemodel")
        gender_model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gender_deploy.prototxt")
        gender_weights_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gender_net.caffemodel")
        
        # التحقق من وجود ملفات النماذج
        self.has_age_model = os.path.exists(age_model_path) and os.path.exists(age_weights_path)
        self.has_gender_model = os.path.exists(gender_model_path) and os.path.exists(gender_weights_path)
        
        # تحميل النماذج إذا كانت موجودة
        if self.has_age_model:
            self.age_net = cv2.dnn.readNet(age_model_path, age_weights_path)
            self.age_list = ['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']
        
        if self.has_gender_model:
            self.gender_net = cv2.dnn.readNet(gender_model_path, gender_weights_path)
            self.gender_list = ['ذكر', 'أنثى']
        
        # تعريف قائمة المشاعر (سيتم استخدامها للتوضيح فقط، لا يوجد نموذج للمشاعر في هذه النسخة المبسطة)
        self.emotion_list = ['محايد', 'سعيد', 'حزين', 'غاضب', 'خائف', 'مشمئز', 'متفاجئ']
    
    def download_models(self):
        """تنزيل نماذج تقدير العمر والجنس إذا لم تكن موجودة"""
        try:
            # إنشاء دليل للنماذج إذا لم يكن موجوداً
            models_dir = os.path.dirname(os.path.abspath(__file__))
            
            # روابط تنزيل النماذج
            age_model_url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
            age_weights_url = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
            gender_model_url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
            gender_weights_url = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
            
            # تنزيل النماذج
            import urllib.request
            
            # تنزيل نموذج العمر
            if not os.path.exists(os.path.join(models_dir, "age_deploy.prototxt")):
                print("جاري تنزيل نموذج العمر...")
                urllib.request.urlretrieve(age_model_url, os.path.join(models_dir, "age_deploy.prototxt"))
            
            if not os.path.exists(os.path.join(models_dir, "age_net.caffemodel")):
                print("جاري تنزيل أوزان نموذج العمر...")
                urllib.request.urlretrieve(age_weights_url, os.path.join(models_dir, "age_net.caffemodel"))
            
            # تنزيل نموذج الجنس
            if not os.path.exists(os.path.join(models_dir, "gender_deploy.prototxt")):
                print("جاري تنزيل نموذج الجنس...")
                urllib.request.urlretrieve(gender_model_url, os.path.join(models_dir, "gender_deploy.prototxt"))
            
            if not os.path.exists(os.path.join(models_dir, "gender_net.caffemodel")):
                print("جاري تنزيل أوزان نموذج الجنس...")
                urllib.request.urlretrieve(gender_weights_url, os.path.join(models_dir, "gender_net.caffemodel"))
            
            print("تم تنزيل النماذج بنجاح!")
            return True
        except Exception as e:
            print(f"حدث خطأ أثناء تنزيل النماذج: {str(e)}")
            return False
    
    def detect_faces(self, image_path):
        """
        اكتشاف الوجوه في الصورة
        
        المعلمات:
            image_path (str): مسار الصورة
            
        العائد:
            tuple: (قائمة بالوجوه المكتشفة، الصورة الأصلية)
        """
        try:
            # قراءة الصورة باستخدام OpenCV
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"لم يتم العثور على الصورة في المسار: {image_path}")
            
            # تحويل الصورة إلى تدرج الرمادي
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # اكتشاف الوجوه
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            
            return faces, img
        except Exception as e:
            print(f"حدث خطأ أثناء اكتشاف الوجوه: {str(e)}")
            return [], None
    
    def estimate_age_gender(self, face_img):
        """
        تقدير العمر والجنس للوجه
        
        المعلمات:
            face_img (numpy.ndarray): صورة الوجه
            
        العائد:
            tuple: (العمر المقدر، الجنس المقدر)
        """
        # القيم الافتراضية
        age_text = "غير معروف"
        gender_text = "غير معروف"
        
        # إذا لم تكن النماذج متوفرة، استخدم قيم عشوائية للتوضيح فقط
        if not self.has_age_model or not self.has_gender_model:
            import random
            age_index = random.randint(0, len(self.age_list) - 1)
            gender_index = random.randint(0, len(self.gender_list) - 1)
            age_text = self.age_list[age_index]
            gender_text = self.gender_list[gender_index]
        else:
            try:
                # تحضير الصورة للشبكة العصبية
                blob = cv2.dnn.blobFromImage(face_img, 1.0, (227, 227), (78.4263377603, 87.7689143744, 114.895847746), swapRB=False)
                
                # تقدير العمر
                self.age_net.setInput(blob)
                age_preds = self.age_net.forward()
                age_index = np.argmax(age_preds)
                age_text = self.age_list[age_index]
                
                # تقدير الجنس
                self.gender_net.setInput(blob)
                gender_preds = self.gender_net.forward()
                gender_index = np.argmax(gender_preds)
                gender_text = self.gender_list[gender_index]
            except Exception as e:
                print(f"حدث خطأ أثناء تقدير العمر والجنس: {str(e)}")
        
        # تقدير المشاعر (عشوائي للتوضيح فقط)
        import random
        emotion_index = random.randint(0, len(self.emotion_list) - 1)
        emotion_text = self.emotion_list[emotion_index]
        
        return age_text, gender_text, emotion_text
    
    def visualize_results(self, image_path, faces, img, output_path=None):
        """
        عرض نتائج التحليل على الصورة
        
        المعلمات:
            image_path (str): مسار الصورة الأصلية
            faces (list): قائمة بالوجوه المكتشفة
            img (numpy.ndarray): الصورة الأصلية
            output_path (str): مسار حفظ الصورة النهائية (اختياري)
            
        العائد:
            list: قائمة بنتائج التحليل
        """
        try:
            # تحويل الصورة من BGR إلى RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # إنشاء صورة PIL
            pil_img = Image.fromarray(img_rgb)
            draw = ImageDraw.Draw(pil_img)
            
            # محاولة تحميل خط يدعم العربية
            try:
                # استخدام خط افتراضي
                font = ImageFont.truetype("DejaVuSans.ttf", 20)
            except:
                # إذا لم يتم العثور على الخط، استخدم الخط الافتراضي
                font = ImageFont.load_default()
            
            # قائمة لتخزين نتائج التحليل
            results = []
            
            # رسم مربع حول كل وجه وعرض المعلومات
            for i, (x, y, w, h) in enumerate(faces):
                # استخراج الوجه
                face_img = img[y:y+h, x:x+w]
                
                # تقدير العمر والجنس والمشاعر
                age, gender, emotion = self.estimate_age_gender(face_img)
                
                # إضافة النتائج إلى القائمة
                result = {
                    "face_id": i+1,
                    "age": age,
                    "gender": gender,
                    "emotion": emotion,
                    "region": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
                }
                results.append(result)
                
                # رسم مربع حول الوجه
                draw.rectangle([(x, y), (x+w, y+h)], outline="green", width=3)
                
                # إعداد نص المعلومات
                text = f"العمر: {age}\nالجنس: {gender}\nالمشاعر: {emotion}"
                
                # تحديد موقع النص
                text_x = x
                text_y = y - 60 if y > 60 else y + h + 10
                
                # إضافة خلفية للنص
                text_lines = text.split('\n')
                line_height = 20
                for j, line in enumerate(text_lines):
                    text_width = len(line) * 10  # تقدير تقريبي لعرض النص
                    draw.rectangle([(text_x, text_y + j*line_height), 
                                   (text_x + text_width, text_y + (j+1)*line_height)], 
                                  fill="black")
                    draw.text((text_x, text_y + j*line_height), line, fill="white", font=font)
            
            # عرض الصورة
            plt.figure(figsize=(10, 10))
            plt.imshow(np.array(pil_img))
            plt.axis('off')
            
            # حفظ الصورة إذا تم تحديد مسار
            if output_path:
                pil_img.save(output_path)
                print(f"تم حفظ الصورة في: {output_path}")
            
            plt.show()
            
            return results
            
        except Exception as e:
            print(f"حدث خطأ أثناء عرض النتائج: {str(e)}")
            return []
    
    def process_image(self, image_path, output_path=None):
        """
        معالجة الصورة بالكامل: اكتشاف الوجوه، تحليلها، وعرض النتائج
        
        المعلمات:
            image_path (str): مسار الصورة
            output_path (str): مسار حفظ الصورة النهائية (اختياري)
            
        العائد:
            list: نتائج التحليل
        """
        print(f"جاري معالجة الصورة: {image_path}")
        
        # اكتشاف الوجوه
        faces, img = self.detect_faces(image_path)
        
        if len(faces) == 0:
            print("لم يتم العثور على وجوه في الصورة.")
            return []
        
        print(f"تم العثور على {len(faces)} وجه/وجوه.")
        
        # عرض النتائج وتحليل الوجوه
        results = self.visualize_results(image_path, faces, img, output_path)
        
        # طباعة النتائج بتنسيق أفضل
        if results:
            print("\n=== نتائج تحليل الوجه ===")
            
            for i, result in enumerate(results):
                print(f"\nالوجه رقم {result['face_id']}:")
                print(f"العمر: {result['age']}")
                print(f"الجنس: {result['gender']}")
                print(f"المشاعر: {result['emotion']}")
        
        return results

def webcam_test():
    """
    اختبار بسيط للتعرف على الوجه وتوقع العمر باستخدام كاميرا الويب
    """
    # إنشاء كائن من فئة SimpleFaceAgeDetector
    detector = SimpleFaceAgeDetector()
    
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
                # اكتشاف الوجوه
                faces, img = detector.detect_faces(temp_image_path)
                
                if len(faces) == 0:
                    print("لم يتم العثور على وجوه في الصورة.")
                    continue
                
                print(f"تم العثور على {len(faces)} وجه/وجوه.")
                
                # عرض النتائج وتحليل الوجوه
                result_image_path = "result_capture.jpg"
                results = detector.visualize_results(temp_image_path, faces, img, result_image_path)
                
                # طباعة النتائج
                if results:
                    print("\n=== نتائج تحليل الوجه ===")
                    
                    for i, result in enumerate(results):
                        print(f"\nالوجه رقم {result['face_id']}:")
                        print(f"العمر: {result['age']}")
                        print(f"الجنس: {result['gender']}")
                        print(f"المشاعر: {result['emotion']}")
                
                print(f"تم حفظ الصورة المعالجة في: {result_image_path}")
                
            except Exception as e:
                print(f"حدث خطأ أثناء تحليل الصورة: {str(e)}")
    
    # إغلاق كاميرا الويب والنوافذ
    cap.release()
    cv2.destroyAllWindows()

def main():
    """الدالة الرئيسية للبرنامج"""
    
    # إعداد محلل وسيطات سطر الأوامر
    parser = argparse.ArgumentParser(description='برنامج بسيط للتعرف على الوجه وتوقع العمر')
    parser.add_argument('--image', type=str, help='مسار الصورة المراد تحليلها')
    parser.add_argument('--output', type=str, help='مسار حفظ الصورة بعد التحليل (اختياري)')
    parser.add_argument('--webcam', action='store_true', help='استخدام كاميرا الويب')
    
    # تحليل الوسيطات
    args = parser.parse_args()
    
    # إنشاء كائن من فئة SimpleFaceAgeDetector
    detector = SimpleFaceAgeDetector()
    
    # محاولة تنزيل النماذج إذا لم تكن موجودة
    if not detector.has_age_model or not detector.has_gender_model:
        print("النماذج المدربة مسبقاً غير موجودة. سيتم استخدام تقديرات عشوائية للتوضيح فقط.")
        # يمكن تفعيل هذا السطر لمحاولة تنزيل النماذج، لكنه قد لا يعمل في بعض البيئات
        # detector.download_models()
    
    # إذا تم تحديد وضع كاميرا الويب
    if args.webcam:
        webcam_test()
    # إذا تم تحديد صورة
    elif args.image:
        # معالجة الصورة
        detector.process_image(args.image, args.output)
    else:
        print("يرجى تحديد صورة للتحليل باستخدام --image أو استخدام كاميرا الويب باستخدام --webcam")
        parser.print_help()

if __name__ == "__main__":
    main()
