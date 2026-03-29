const input = document.getElementById("fileInput");
const preview = document.getElementById("preview");

input.onchange = () => {
    const file = input.files[0];
    if (file) {
        preview.src = URL.createObjectURL(file);
        preview.style.display = "block";
    }
};