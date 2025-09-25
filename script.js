document.addEventListener('DOMContentLoaded', () => {
    const imageUpload = document.getElementById('image-upload');
    const imagePreview = document.getElementById('image-preview');
    const previewText = document.getElementById('preview-text');
    const classifyBtn = document.getElementById('classify-btn');
    const resultContainer = document.getElementById('result-container');

    let selectedFile = null;

    imageUpload.addEventListener('change', (event) => {
        selectedFile = event.target.files[0];
        if (selectedFile) {
            const reader = new FileReader();
            reader.onload = (e) => {
                imagePreview.src = e.target.result;
                imagePreview.style.display = 'block';
                previewText.style.display = 'none';
                classifyBtn.disabled = false;
                resultContainer.innerHTML = '';
            };
            reader.readAsDataURL(selectedFile);
        }
    });

    classifyBtn.addEventListener('click', async () => {
        if (!selectedFile) return;

        resultContainer.innerHTML = '<p>Classifying...</p>';
        classifyBtn.disabled = true;

        const formData = new FormData();
        formData.append('file', selectedFile);

        try {
            // This is the URL of your running Flask server
            const response = await fetch('http://127.0.0.1:5000/predict', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                throw new Error('Server response was not ok.');
            }

            const data = await response.json();

            if (data.error) {
                throw new Error(data.error);
            }

            resultContainer.innerHTML = `
                <p>Prediction: <span style="color: #28a745;">${data.prediction}</span></p>
                <p>Confidence: ${data.confidence}</p>
            `;

        } catch (error) {
            resultContainer.innerHTML = `<p style="color: red;">Error: ${error.message}</p>`;
        } finally {
            classifyBtn.disabled = false;
        }
    });
});