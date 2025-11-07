import cv2
import easyocr
from ultralytics import YOLO
import re
import torch
import numpy as np

class ImprovedPlateOCR:
    def __init__(self, yolo_model_path='best.pt'):
        self.yolo_model = YOLO(yolo_model_path)
        # Initialize EasyOCR with allowlist (digits and letters only)
        self.reader = easyocr.Reader(
            ['en'], 
            gpu=torch.cuda.is_available(),
            model_storage_directory='models'
        )
        self.detected_plates = []
        
    def enhance_plate_image(self, plate_img):
        """Advanced preprocessing for better OCR accuracy"""
        # Resize to larger size for better OCR
        height, width = plate_img.shape[:2]
        scale = 3  # Upscale 3x
        plate_img = cv2.resize(plate_img, (width * scale, height * scale), 
                               interpolation=cv2.INTER_CUBIC)
        
        # Convert to grayscale
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        
        # Denoise
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        
        # Increase contrast with CLAHE
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        contrast = clahe.apply(denoised)
        
        # Sharpen the image
        kernel = np.array([[-1,-1,-1],
                          [-1, 9,-1],
                          [-1,-1,-1]])
        sharpened = cv2.filter2D(contrast, -1, kernel)
        
        # Apply adaptive thresholding
        binary = cv2.adaptiveThreshold(
            sharpened, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Optional: Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        return cleaned
    
    def fix_character_confusion(self, text):
        """Fix common OCR character confusion based on license plate patterns"""
        text = text.upper().strip()
        
        # Common license plate patterns (adjust for your region)
        # Example: ABC1234 (3 letters + 4 digits) or 12ABC34 (varies)
        
        # Strategy: Use position-based correction
        # If we know positions should be letters or numbers
        
        corrected = list(text)
        
        for i, char in enumerate(corrected):
            # Check if character should likely be a digit
            if self._should_be_digit(text, i):
                if char == 'S': corrected[i] = '5'
                elif char == 'O': corrected[i] = '0'
                elif char == 'I': corrected[i] = '1'
                elif char == 'Z': corrected[i] = '2'
                elif char == 'E': corrected[i] = '3'
                elif char == 'A': corrected[i] = '4'
                elif char == 'G': corrected[i] = '6'
                elif char == 'B': corrected[i] = '8'
                elif char == 'Q': corrected[i] = '0'
            
            # Check if character should likely be a letter
            elif self._should_be_letter(text, i):
                if char == '5': corrected[i] = 'S'
                elif char == '0': corrected[i] = 'O'
                elif char == '1': corrected[i] = 'I'
                elif char == '3': corrected[i] = 'E'
                elif char == '8': corrected[i] = 'B'
        
        return ''.join(corrected)
    
    def _should_be_digit(self, text, index):
        """Heuristic: determine if position should be a digit"""
        # Count surrounding digits
        surrounding_digits = 0
        for i in range(max(0, index-2), min(len(text), index+3)):
            if i != index and text[i].isdigit():
                surrounding_digits += 1
        return surrounding_digits >= 2
    
    def _should_be_letter(self, text, index):
        """Heuristic: determine if position should be a letter"""
        # Count surrounding letters
        surrounding_letters = 0
        for i in range(max(0, index-2), min(len(text), index+3)):
            if i != index and text[i].isalpha():
                surrounding_letters += 1
        return surrounding_letters >= 2
    
    def clean_plate_text(self, text):
        """Clean and validate license plate text"""
        # Remove all non-alphanumeric
        text = re.sub(r'[^A-Z0-9]', '', text.upper())
        
        # Apply character confusion fixes
        text = self.fix_character_confusion(text)
        
        return text
    
    def validate_plate(self, text):
        """Validate if text looks like a real license plate"""
        if len(text) < 4 or len(text) > 10:
            return False
        
        # Should have mix of letters and numbers
        has_letter = any(c.isalpha() for c in text)
        has_digit = any(c.isdigit() for c in text)
        
        return has_letter and has_digit
    
    def get_best_ocr_result(self, plate_img):
        """Try multiple OCR approaches and pick best result"""
        results = []
        
        # Method 1: Original image
        try:
            ocr1 = self.reader.readtext(plate_img, detail=1, paragraph=False)
            text1 = ''.join([det[1] for det in ocr1 if det[2] > 0.3])
            results.append(self.clean_plate_text(text1))
        except:
            pass
        
        # Method 2: Enhanced image
        try:
            enhanced = self.enhance_plate_image(plate_img)
            ocr2 = self.reader.readtext(enhanced, detail=1, paragraph=False)
            text2 = ''.join([det[1] for det in ocr2 if det[2] > 0.3])
            results.append(self.clean_plate_text(text2))
        except:
            pass
        
        # Method 3: Inverted image (white text on dark background)
        try:
            gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
            inverted = cv2.bitwise_not(gray)
            ocr3 = self.reader.readtext(inverted, detail=1, paragraph=False)
            text3 = ''.join([det[1] for det in ocr3 if det[2] > 0.3])
            results.append(self.clean_plate_text(text3))
        except:
            pass
        
        # Filter valid plates and pick the longest one (usually most complete)
        valid_results = [r for r in results if self.validate_plate(r)]
        
        if valid_results:
            # Return longest valid result
            return max(valid_results, key=len)
        elif results:
            # Return longest result even if not validated
            return max(results, key=len)
        
        return ""
    
    def process_video(self, video_source, confidence_threshold=0.5, display_resolution=(1920, 1080)):
        """Process video with improved OCR"""
        cap = cv2.VideoCapture(video_source)
        frame_count = 0
        
        # Create resizable window and set resolution
        cv2.namedWindow('License Plate Detection', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('License Plate Detection', display_resolution[0], display_resolution[1])
        
        # Track recent detections to reduce duplicates
        recent_plates = {}
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Run YOLO detection
            results = self.yolo_model(frame, verbose=False)
            
            for result in results:
                boxes = result.boxes
                
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    confidence = float(box.conf[0])
                    
                    if confidence > confidence_threshold:
                        # Add padding around detection for better OCR
                        padding = 10
                        x1 = max(0, x1 - padding)
                        y1 = max(0, y1 - padding)
                        x2 = min(frame.shape[1], x2 + padding)
                        y2 = min(frame.shape[0], y2 + padding)
                        
                        plate_crop = frame[y1:y2, x1:x2]
                        
                        if plate_crop.size == 0:
                            continue
                        
                        # Get best OCR result
                        plate_text = self.get_best_ocr_result(plate_crop)
                        
                        if plate_text and len(plate_text) >= 4:
                            # Avoid duplicate detections in consecutive frames
                            if plate_text not in recent_plates or \
                               frame_count - recent_plates[plate_text] > 30:
                                
                                recent_plates[plate_text] = frame_count
                                
                                # Separate digits and letters
                                digits = ''.join([c for c in plate_text if c.isdigit()])
                                letters = ''.join([c for c in plate_text if c.isalpha()])
                                
                                print(f"Frame {frame_count}: {plate_text} | "
                                      f"Letters: {letters} | Digits: {digits} | "
                                      f"Conf: {confidence:.2f}")
                                
                                self.detected_plates.append({
                                    'frame': frame_count,
                                    'plate': plate_text,
                                    'letters': letters,
                                    'digits': digits,
                                    'confidence': confidence
                                })
                                
                                # Draw on frame
                                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                cv2.putText(frame, plate_text, (x1, y1-10),
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            
            # Resize frame to display resolution for better viewing
            display_frame = cv2.resize(frame, display_resolution, interpolation=cv2.INTER_LINEAR)
            
            # Display
            cv2.imshow('License Plate Detection', display_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Print summary
        self.print_summary()
    
    def print_summary(self):
        """Print detection summary"""
        print("\n" + "="*60)
        print("DETECTION SUMMARY")
        print("="*60)
        print(f"Total detections: {len(self.detected_plates)}")
        
        unique_plates = set([p['plate'] for p in self.detected_plates])
        print(f"Unique plates: {len(unique_plates)}")
        print("\nDetected Plates:")
        for plate in sorted(unique_plates):
            print(f"  {plate}")
        print("="*60)


def main():
    """Main function"""
    ocr = ImprovedPlateOCR(yolo_model_path='F:\\CODE\\yolo\\runs\\detect\\train8\\weights\\best.pt')
    
    # Process video or webcam
    ocr.process_video(
        video_source='F:\\CODE\\yolo\\venv\\2103099-uhd_3840_2160_30fps.mp4',  # or 0 for webcam
        confidence_threshold=0.3,
        display_resolution=(1920, 1080)  # Set window resolution to 1920x1080
    )


if __name__ == '__main__':
    main()