fn marker_case() {
    let a = 1;
    let b = 2;
    let c = 3;
    let d = 4;
    let marker = "// not a comment /* nor that */";
    let e = 5;
    let f = 6;
    let g = 7;
    let h = 8;
    println!("{a}{b}{c}{d}{e}{f}{g}{h}");
}

