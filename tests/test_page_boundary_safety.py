"""Regression tests for destructive automatic crops of forms/tables.

All images are synthetic: no bundled user documents and no OCR model required.
"""
import unittest
import cv2
import numpy as np

from src.preprocessing.document import DocumentPreprocessor, detect_document_quad_detailed


def scan_with_table(width=820,height=1160):
    page=np.full((height,width,3),251,np.uint8)
    def text(value,x,y,scale=.62):
        cv2.putText(page,value,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,(25,25,25),2,cv2.LINE_AA)
    text("DOCUMENT HEADER - ORIGINAL PAGE",65,65, .78)
    for y in (112,151,190,229):
        text("Text outside the table must be preserved.",75,y)
    x1,x2=int(width*.12),int(width*.92)
    y1,y2=int(height*.30),int(height*.78)
    cv2.rectangle(page,(x1,y1),(x2,y2),(30,30,30),2)
    for x in (x1+(x2-x1)//3,x1+2*(x2-x1)//3):
        cv2.line(page,(x,y1),(x,y2),(30,30,30),2)
    for y in (y1+48,y1+(y2-y1)//2):
        cv2.line(page,(x1,y),(x2,y),(30,30,30),2)
    text("Inside table",x1+12,y1+32)
    text("Data",x1+12,y1+90)
    for k,y in enumerate((int(height*.84),int(height*.88),int(height*.92))):
        text(f"Footer content {k+1} must not disappear.",75,y)
    return page

def run_auto(image):
    return DocumentPreprocessor({"mode":"auto","perspective_mode":"auto",
        "illumination":False,"clahe":False,"sharpen":False,"resize":False}).process(image)

class PageBoundarySafetyTests(unittest.TestCase):
    def test_portrait_scan_table_not_mistaken_for_page(self):
        page=scan_with_table()
        result=run_auto(page)
        b=result.info["perspective_detection"]
        self.assertEqual(result.image.shape,page.shape)
        self.assertFalse(b["should_warp"])
        self.assertFalse(b["crop_only"])
        self.assertGreater(len(b["guard_rejections"]),0)
        self.assertIn("perspective_guard_keep_full_page",result.info["steps"])
        # Substantial dark ink in header and footer survives, pixel for pixel
        # (enhancements disabled and this synthetic scan is not skewed).
        np.testing.assert_array_equal(result.image[:250],page[:250])
        np.testing.assert_array_equal(result.image[950:],page[950:])

    def test_landscape_scan_with_table_stays_landscape(self):
        page=scan_with_table(1200,820)
        result=run_auto(page)
        self.assertEqual(result.image.shape,page.shape)
        self.assertFalse(result.info["perspective_detection"]["should_warp"])
        self.assertFalse(result.info["perspective_detection"]["crop_only"])

    def test_perspective_photo_with_table_still_warps_outer_page(self):
        page=scan_with_table(720,1018)
        h,w=page.shape[:2]
        dst=np.float32([[105,90],[840,55],[815,1150],[70,1090]])
        src=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
        matrix=cv2.getPerspectiveTransform(src,dst)
        photo=cv2.warpPerspective(page,matrix,(920,1220),borderValue=(45,60,75))
        b=detect_document_quad_detailed(photo)
        self.assertTrue(b.should_warp,b)
        self.assertIsNotNone(b.points)
        detected=np.asarray(b.points)
        self.assertLess(float(np.max(np.linalg.norm(detected-dst,axis=1))),28)
        out=run_auto(photo)
        self.assertGreater(out.image.shape[0],out.image.shape[1])

    def test_manual_crop_remains_explicitly_available(self):
        page=scan_with_table()
        result=DocumentPreprocessor({"mode":"manual","perspective_mode":"manual",
            "perspective_points":[[100,350],[740,350],[740,900],[100,900]],
            "illumination":False,"clahe":False,"sharpen":False,"resize":False}).process(page)
        self.assertIn("perspective_manual",result.info["steps"])
        self.assertEqual(result.image.shape[:2],(550,640))

    def test_perspective_off_never_crops(self):
        page=scan_with_table()
        result=DocumentPreprocessor({"mode":"auto","perspective_mode":"off",
            "illumination":False,"clahe":False,"sharpen":False,"resize":False}).process(page)
        self.assertEqual(result.image.shape,page.shape)
        self.assertNotIn("perspective_detection",result.info)

if __name__=="__main__":
    unittest.main()
