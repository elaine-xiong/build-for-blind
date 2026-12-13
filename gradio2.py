import gradio as gr
import cv2
with gr.Blocks() as demo:
    #行排布 row
    gr.Markdown("# DO YOU WANT TO KNOW WHAT'S IN YOUR IMAGE?")
    with gr.Row():
        #gr.Markdown("# CHANGE IMAGE CLOR TO GRAY SCALE")
        input_img = gr.Image()
        with gr.Column():
            green_btn = gr.Button("CHANGE!!!")
            output_img = gr.Image()
    green_btn = gr.Button("CHANGE!!!")
    
    @green_btn.click(inputs=input_img, outputs=output_img)
    #按下按钮触发函数
    def change_img(img):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return img
demo.launch()
        
